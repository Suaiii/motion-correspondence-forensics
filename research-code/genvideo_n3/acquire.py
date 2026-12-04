"""Acquire author-published GenVideo and CVDF Kinetics media on the research server."""
import argparse
import hashlib
import io
import json
import random
import re
import shutil
import struct
import tarfile
import time
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

ROOT = Path("data/genvideo_n3_20261201").resolve()
PIKA = ("https://modelscope.cn/datasets/cccnju/GenVideo-100K/resolve/"
        "fbdf4a4ac64fa4e43fda3cbe74cb0535443c545e/pika.tar.gz")
PIKA_SHA = "05b4417da79c505c6e1dd398ba3d9c75b1899bd8e3e660f1a802e169cd76e7d0"
VAL = ("https://modelscope.cn/datasets/cccnju/Gen-Video/resolve/"
       "8992a23d4abbea645fc4857dc42f06e61d7401d1/GenVideo-Val.zip")
VAL_SIZE = 13_934_051_816
MIN_FREE = 4 * 1024**3
VIDEO = {".mp4", ".webm", ".mov", ".mkv", ".avi"}


def read_range(url, size, start, count):
    end = start + count - 1
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=25) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError("unexpected range response")
                payload = response.read(count + 1)
                if len(payload) != count:
                    raise ValueError("incorrect range length")
                return payload
        except (OSError, ValueError) as exc:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


class RangeReader(io.RawIOBase):
    def __init__(self, url, size, block_size=65536):
        self.url, self.size, self.pos = url, size, 0
        self.start, self.buffer = 0, b""
        self.block_size = block_size

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise ValueError("negative offset")
        return self.pos

    def read(self, count=-1):
        available = max(0, self.size - self.pos)
        count = available if count < 0 else min(count, available)
        if not count:
            return b""
        if count > 64 * 1024**2:
            raise ValueError("range exceeds cap")
        offset = self.pos - self.start
        if offset < 0 or offset + count > len(self.buffer):
            self.start = self.pos
            self.buffer = read_range(self.url, self.size, self.pos, min(available, max(count, self.block_size)))
            offset = 0
        self.pos += count
        return self.buffer[offset:offset + count]


def save(root, group, member, payload, source, ancestor):
    path = root / "media" / group / PurePosixPath(member).name
    path.parent.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"conflicting member name: {path}")
    else:
        if shutil.disk_usage(root).free - len(payload) < MIN_FREE:
            raise OSError("data disk reached the 4 GiB reserve")
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return dict(path=str(path), member=member, ancestor_id=ancestor, group=group, source=source,
                sha256=checksum, size=len(payload))


class HashingReader:
    def __init__(self, stream):
        self.stream, self.sha = stream, hashlib.sha256()
        self.bytes = 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.sha.update(data)
        self.bytes += len(data)
        return data


def extract_tar(root, url, group, limit, out, ancestors=None, whole_sha=None):
    count = 0
    if group == "kinetics400":
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=15) as first:
            size = int(first.headers["Content-Range"].split("/")[-1])
        reader = RangeReader(url, size, block_size=8 * 1024**2)
    else:
        reader = urllib.request.urlopen(url, timeout=60)
    with reader as response:
        stream = HashingReader(response)
        with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1024 * 1024) as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if not member.isreg() or name.suffix.lower() not in VIDEO or not 0 < member.size < 64 * 1024**2:
                    continue
                if group == "kinetics400":
                    match = re.fullmatch(r"([A-Za-z0-9_-]{11})_\d+_\d+", name.stem)
                    if not match:
                        continue
                    ancestor = "youtube:" + match[1]
                    if ancestor in ancestors:
                        continue
                else:
                    ancestor = "genvideo-pika-asset:" + name.stem
                with archive.extractfile(member) as handle:
                    payload = handle.read()
                record = save(root, group, member.name, payload, url, ancestor)
                out.write(json.dumps(record) + "\n")
                out.flush()
                if ancestors is not None:
                    ancestors.add(ancestor)
                count += 1
                if count % 250 == 0:
                    print(group, count, stream.bytes, flush=True)
                if limit and count >= limit:
                    break
        if whole_sha:
            while stream.read(1024 * 1024):
                pass
            if stream.sha.hexdigest() != whole_sha:
                raise ValueError("downloaded Pika archive SHA-256 mismatch")
        print(group, url, count, stream.bytes, stream.sha.hexdigest(), flush=True)
    return count


def acquire_train(root, group, target):
    work = root / "receipts"
    if group == "pika":
        with (work / "pika.jsonl").open("w", buffering=1) as out:
            count = extract_tar(root, PIKA, "pika", None, out, whole_sha=PIKA_SHA)
        (work / "pika_complete.json").write_text(json.dumps(dict(count=count, archive_sha256=PIKA_SHA)))
    else:
        paths = (root / "upstream/k400_train_path.txt").read_text().split()
        random.Random(20261201).shuffle(paths)
        ancestors, count = set(), 0
        with (work / "kinetics400.jsonl").open("w", buffering=1) as out:
            for url in paths:
                if not url.startswith("https://s3.amazonaws.com/kinetics/400/train/"):
                    raise ValueError("unexpected Kinetics shard URL")
                try:
                    count += extract_tar(root, url, group, min(target - count, 350), out, ancestors)
                except (OSError, ValueError, tarfile.TarError) as exc:
                    count = len(ancestors)
                    print(f"{url}: {exc}; continuing with {count} receipts", flush=True)
                if count >= target:
                    break
        if count != target:
            raise ValueError(f"expected {target}, extracted {count}")
        (work / "kinetics400_complete.json").write_text(json.dumps(dict(count=count, shard_seed=20261201)))


def acquire_val(root, real_count, each):
    by_group = defaultdict(list)
    with zipfile.ZipFile(RangeReader(VAL, VAL_SIZE)) as archive:
        for info in archive.infolist():
            member = PurePosixPath(info.filename)
            if not member.parts or member.parts[0] != "GenVideo-Val" or member.suffix.lower() not in VIDEO:
                continue
            if len(member.parts) == 3 and member.parts[1] == "Real":
                by_group["msrvtt"].append(info)
            elif len(member.parts) == 4 and member.parts[1] == "Fake":
                by_group[member.parts[2]].append(info)
    if len(by_group) != 11:
        raise ValueError("expected MSR-VTT and all ten GenVideo generators")
    ranked = lambda info: hashlib.sha256(("n3-20261201:" + info.filename).encode()).digest()
    selection = [(g, i) for g, files in sorted(by_group.items())
                 for i in sorted(files, key=ranked)[:real_count if g == "msrvtt" else each]]
    selected = [dict(group=g, member=i.filename, bytes=i.file_size, crc32=i.CRC) for g, i in selection]
    (root / "upstream/val_selection.json").write_text(json.dumps(selected, indent=2) + "\n")

    def fetch(item):
        group, info = item
        span = min(VAL_SIZE - info.header_offset, info.compress_size + 2048)
        raw = read_range(VAL, VAL_SIZE, info.header_offset, span)
        signature, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack_from(
            "<4s5H3I2H", raw
        )
        local_name = raw[30:30 + name_len].decode("utf-8" if flags & 0x800 else "cp437")
        if signature != b"PK\x03\x04" or flags & 1 or local_name != info.orig_filename:
            raise ValueError(f"unexpected ZIP member header: {info.filename}")
        start = 30 + name_len + extra_len
        compressed = raw[start:start + info.compress_size]
        if len(compressed) != info.compress_size:
            raise ValueError(f"truncated ZIP member: {info.filename}")
        if method == zipfile.ZIP_STORED:
            payload = compressed
        elif method == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(compressed, -15)
        else:
            raise ValueError(f"unsupported ZIP method: {method}")
        if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
            raise ValueError(f"size or CRC mismatch: {info.filename}")
        stem = PurePosixPath(info.filename).stem
        return save(root, group, info.filename, payload, VAL, f"genvideo-val:{group}:{stem}")

    counts = Counter()
    with ThreadPoolExecutor(max_workers=10) as workers, (root / "receipts/val.jsonl").open("w", buffering=1) as out:
        for record in workers.map(fetch, selection):
            counts[record["group"]] += 1
            out.write(json.dumps(record) + "\n")
    (root / "receipts/val_complete.json").write_text(json.dumps(dict(counts=counts, source_entries={g:len(x) for g,x in by_group.items()})))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("kinetics400", "pika", "val"))
    parser.add_argument("--target", type=int, default=2400)
    parser.add_argument("--each", type=int, default=60)
    options = parser.parse_args()
    (ROOT / "receipts").mkdir(parents=True, exist_ok=True)
    if options.group == "val":
        acquire_val(ROOT, options.target, options.each)
    else:
        acquire_train(ROOT, options.group, options.target)
