"""Read public ZIP64 directories only. Output metadata for the private CPU inventory."""

from collections import Counter
import csv
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index_aigvdb_native_archives import ARCHIVES, BASE_URL, REVISION
from plan_aigvdb_native_holdout import VIDEO_NAME


RESEARCH = Path(__file__).resolve().parents[3]/'research'
DATA = RESEARCH/'archive/datasets'
PLAN = RESEARCH/'records/R-016-snn-robustness-plan-20261127/AIGVDB_NATIVE_HOLDOUT_PLAN_20261210.json'
VRIPT = RESEARCH/'archive/records/R-012-g1-anchor-lock-20261121/vript_candidate_table.csv'
MIRROR = 'hf-mirror.com'
BOUNDS = {'real': (94239925520, 94237651061), 'HunyuanVideo': (4044024724, 4042345590),
          'Wan2.1': (86046628245, 86044828271)}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def checked(path, revision):
    receipt = json.loads(path.with_name(path.name + '.receipt.json').read_text())
    content = path.read_bytes()
    require(receipt['revision'] == revision and len(content) == receipt['bytes']
            and sha256(content).hexdigest() == receipt['sha256'], 'Version mismatch: ' + path.name)
    return content.decode().splitlines(), receipt


class Directory(BytesIO):
    def __init__(self, content, offset):
        super().__init__(content)
        self.start = offset

    def tell(self):
        return self.start + super().tell()

    def seek(self, offset, whence=0):
        return self.start + super().seek(offset - self.start if whence == 0 else offset, whence)


def read_directory(name, expected, test, test_sha, wanted, blocked):
    size, start = BOUNDS[name]
    official = BASE_URL + '/' + ARCHIVES[name]
    url = official.replace('huggingface.co', MIRROR)

    def fetch(left, right):
        require(start <= left <= right < size and right-left < 3000000, 'Outside central directory')
        request = Request(url, headers={'Range':f'bytes={left}-{right}', 'Accept-Encoding':'identity'})
        with urlopen(request, timeout=45) as reply:
            require(reply.status == 206 and reply.getheader('Content-Range') == f'bytes {left}-{right}/{size}',
                    'Unbounded or changed range: ' + name)
            data = reply.read(right-left+2)
            require(len(data) == right-left+1, 'Incomplete range: ' + name)
            return data

    tail = fetch(size-98, size-1)
    require(tail[:4] == b'PK\x06\x06' and tail[-42:-38] == b'PK\x06\x07' and tail[-22:-18] == b'PK\x05\x06',
            'Missing ZIP64 trailer')
    count, length, offset = struct.unpack_from('<QQQ', tail, 32)
    require(offset == start and offset+length == size-98, 'ZIP64 directory boundary')
    directory = fetch(start, size-99) + tail
    with ZipFile(Directory(directory, start)) as archive:
        require(len(archive.infolist()) == count, 'ZIP64 count')
        matches, entries = [], {}
        for member in archive.infolist():
            if member.is_dir():
                continue
            leaf = member.filename.removeprefix('videos/')
            if leaf in test:
                matches.append(dict(filename=leaf, file_size=member.file_size, compress_size=member.compress_size,
                                    crc32=member.CRC, header_offset=member.header_offset,
                                    compression=member.compress_type))
            elif leaf in wanted:
                require(leaf not in entries and member.file_size > 0, 'Ambiguous catalog name')
                entries[leaf] = [member.file_size, member.CRC]
    reference = dict(archive=name, revision=REVISION, url=official, archive_size=size,
                     official_test_split_sha256=test_sha, members=matches)
    digest = sha256((json.dumps(reference, separators=(',', ':')) + '\n').encode()).hexdigest()
    require(digest == expected and len(matches) == len(test), name + ': historical index mismatch')
    blocked.update((item['file_size'], item['crc32']) for item in matches)
    return entries, dict(bytes=size, directory_start=start, read_bytes=len(directory), directory_entries=count,
                         directory_and_tail_sha256=sha256(directory).hexdigest(), prior_catalog_sha256=digest,
                         train_val_matches=len(entries))


def external():
    receipts, groups, candidates = {}, {}, {}
    names_by_family = {'hd_vg_130m':[], 'cogvideo':[]}
    for label, pattern in [('Pair1', r'([A-Za-z0-9_-]{11})-Scene-\d+\.mp4'),
                           ('Pair2', r'\d+___([A-Za-z0-9_-]{11})\.\d+_\d+\.mp4')]:
        lines, receipt = checked(DATA/'GenVidBench'/(label + '_labels.txt'), '701cafb6f999d7ea0cbf3c354df6177311a4d824')
        receipts[label] = receipt
        names, strata, ids = set(), Counter(), Counter()
        for line in lines:
            path, target = line.rsplit(maxsplit=1)
            pair, family, member = path.split('/')
            require(path not in names and pair == label and target in ('0', '1'), 'Pair label')
            names.add(path)
            strata[family + ':' + target] += 1
            if family in names_by_family:
                names_by_family[family].append(sha256(member.encode()).hexdigest())
            if target == '0':
                match = re.fullmatch(pattern, member)
                require(match and family in ('vript', 'hd_vg_130m'), 'Unmapped real label')
                ids[match[1]] += 1
        groups[label] = dict(names=len(names), labels=dict(strata), zero_label_keys=len(ids),
                             repeated_keys=sum(count > 1 for count in ids.values()), largest=max(ids.values()))
        candidates[label] = dict(ids)
    return dict(receipts=receipts, groups=groups, keys=candidates, name_hashes=names_by_family)


def collect(blocked):
    plan = json.loads(PLAN.read_text())
    require(plan['official_revision'] == REVISION, 'AIGVDBench version')
    members, splits = {}, {}
    for label in ('train', 'val', 'test'):
        rows, receipt = checked(DATA/'AIGVDBench'/f'Split_{label}.jsonl', REVISION)
        require(receipt['sha256'] == plan['official_split_sha256'][label], label)
        names = {json.loads(line)['Video_id'] for line in rows}
        require(len(names) == len(rows), 'Duplicate filename')
        members[label] = names
        splits[label] = receipt
    eligible = {name for name in members['train'] | members['val'] if VIDEO_NAME.fullmatch(name)}
    require(eligible.isdisjoint(members['test']) and len(eligible) == 16996, 'Official filenames')
    records, archives = {}, {}
    for role in ARCHIVES:
        records[role], archives[role] = read_directory(role, plan['archive_catalog_sha256'][role], members['test'],
                                                       splits['test']['sha256'], eligible, blocked)
    vript_digest = sha256(VRIPT.read_bytes()).hexdigest()
    require(vript_digest == 'a7914060a98db2dddb80dbf337576e30af2041ec779a8a489a03e5bac6612cf9', 'Vript table')
    with VRIPT.open() as source:
        vript = sorted({row['source_video_id'] for row in csv.DictReader(source)})
    return dict(revision=REVISION, host=MIRROR, splits=splits, archives=archives, inventory=records,
                vript=vript, vript_sha256=vript_digest, external=external())


if __name__ == '__main__':
    require(sys.argv[1:] in ([], ['--block-test']), 'Expected no argument or --block-test')
    excluded = set()
    result = collect(excluded)
    encoded = json.dumps(result, sort_keys=True, separators=(',', ':')).encode()
    if sys.argv[1:]:
        matches = {role:sorted(name for name, value in entries.items() if tuple(value) in excluded)
                   for role, entries in result['inventory'].items()}
        print(json.dumps(dict(public=sha256(encoded).hexdigest(), matches=matches), sort_keys=True))
    else:
        sys.stdout.buffer.write(gzip.compress(encoded, mtime=0))
