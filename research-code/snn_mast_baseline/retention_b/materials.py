"""Metadata-only source exclusion. Never opens media, scores, or project reserves."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys


HERE = Path(__file__).resolve().parent
PUBLIC = '84f0526c5295ad89d09f62a490a5d4fb8c99c446d61b11e49948f0c79c192882'
OLD = 'ca3fd6d0b6927d0d16d52a96fc491c157a3907fe928f75dcd87615804ce656a1'
TEMPORAL = 'runs/r016_temporal_20261210/'
SPLITS = Path('data/video_evidence_expansion_20261008/sources/AIGVDBench')
LEDGERS = {
    'N3': ('runs/r016_training_20261201/n3/manifest.jsonl',
           '0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838'),
    'N2': ('runs/r016_training_20261201/n2/manifest.jsonl',
           '68b61b6f564656756ce1fb189b3635249938255367ff58711a36d55a34a572cc'),
    'H1': ('runs/snn_h1_20261128/samples.jsonl',
           '97522796df647de0d93a7693d55c69d6bd567cdcdb73e54ca58ab1c34c39bfec'),
    'H3': ('runs/snn_h3_20261128/responses.jsonl',
           'bbed02309ddfde63df0a83fec111f3e8bc0ae82ac3ba58603fb8af64c1553ee2'),
    'AIGVD_cal': (TEMPORAL + 'real_cal_aigvdb_v1/calibration_manifest.jsonl',
                  'ea458c23f44f9c29b4ab521289d42a8b224b51d58c90946240cb381a07576c0c'),
    'OpenVid_cal': (TEMPORAL + 'real_cal_openvid_manifest_v2/calibration_manifest.jsonl',
                    '84c62d63887da52fde5b63a376bb467848f4c19a48cc650773b449d99ac518df'),
    'old_development': ('data/dev_test/aigvdbench/RECEIPT.json',
                        'c2c018b71d8a41c0a968674f10e40b88b3e66b6c1e53eaadc46459a4bc9f3fed'),
    'expansion': ('data/video_evidence_expansion_20261008/range_subset_v1/operational/catalog.jsonl',
                  'cf324c47bb82013658a990204f8a34d9a973c04ad867d944e96766b6dae85273'),
    'overlay': ('runs/v1_acceptance_20261009/data_audit/real_provenance_v1/delivery/real_provenance_overlay.jsonl',
                '2486923fc848777d1192b205b47bfa08c54314ab48990bb6d81e826543d0d14f'),
    'OpenVidHD': (TEMPORAL + 'real_cal_openvid_manifest_v2/OpenVidHD.json',
                  '2292ffafc71ae6937998cd03e8d8bfab5dba1132afdf52515972bb466cd49db6')}
PAST = {'hd_vg_130m': ('data/hdvg_prefix100_v2/records',
                       'f6eed399cf29a461e1fd7d46ce83b93f5802b5ac63d86d27a358b653d090a59b'),
        'cogvideo': ('data/cogvideo_cached_recovery_v1/records',
                     'eff8c95bd01bf58dcfaf90b6330df202a3fdabd2b3039a84b264f0a39fbfc199')}
NAME = re.compile(r'([A-Za-z0-9_-]{11})_\d+_\d+to\d+\.mp4')
KEY = re.compile(r'[A-Za-z0-9_-]{11}')


def require(valid, message):
    if not valid:
        raise ValueError(message)


def verified(path, digest):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == digest, path)
    return raw


def lines(name):
    return (json.loads(line) for line in verified(*LEDGERS[name]).splitlines())


def read_splits(public):
    splits, names, prompts, summary = {}, defaultdict(set), {}, {}
    for part in ('train', 'val', 'test'):
        payload = verified(SPLITS/f'Split_{part}.jsonl', public['splits'][part]['sha256'])
        rows = payload.splitlines()
        ids = Counter()
        for line in rows:
            record = json.loads(line)
            name = record['Video_id']
            match = NAME.fullmatch(name)
            if not match:
                continue
            source = match[1]
            ids[source] += 1
            if part != 'test':
                names[source].add(name)
                prompts[name] = ' '.join(record['Video_Prompts'].split()).casefold()
        splits[part] = set(ids)
        summary[part] = dict(rows=len(rows), invalid=len(rows)-sum(ids.values()), keys=len(ids))
    eligible = set(names) - splits['test']
    require(len(names) == 15457 and len(eligible) == 14983 and len(splits['train'] & splits['val']) == 446
            and len(prompts) == 16996 and len(splits['test']) == 2953, 'Split drift')
    require(all(set(archive) == set(prompts) for archive in public['inventory'].values()), 'Member mismatch')
    return splits, names, prompts, summary


def prior_keys(public):
    pools = {}
    for name in ('N3', 'N2', 'H1', 'H3', 'AIGVD_cal', 'OpenVid_cal'):
        ids = set()
        for item in lines(name):
            origin = item.get('source_video_id')
            ancestor = item.get('ancestor_id', item.get('split_group_id', ''))
            if not origin and isinstance(ancestor, str) and ancestor.startswith('youtube:'):
                origin = ancestor.removeprefix('youtube:')
            if isinstance(origin, str) and KEY.fullmatch(origin):
                if name in ('H1', 'H3'):
                    require(ancestor == 'youtube:' + origin, 'Unverified H1/H3 source')
                ids.add(origin)
        pools[name] = ids
    old = set.union(*(pools[key] for key in ('N3', 'N2', 'H1', 'H3', 'AIGVD_cal')))
    serialized = ''.join(json.dumps(dict(source_video_id=value))+'\n' for value in sorted(old))
    require(len(old) == 10304 and sha256(serialized.encode()).hexdigest() == OLD, 'Frozen prior source ledger')
    pools['old_development'] = {item['source_video_id'] for item in json.loads(verified(*LEDGERS['old_development']))['files']}
    pools['expansion'] = {item['source_video_id_candidate'] for item in lines('expansion') if item['generator'] is None}
    provenance = list(lines('overlay'))
    require(not any(item['formal_final_set'] for item in provenance), 'Not a development table')
    for cohort in ('Vript', 'YouTube_collection'):
        pools[cohort] = {item['raw_source_id'] for item in provenance if item['source_cohort'] == cohort
                         and item['platform'] == 'YouTube' and KEY.fullmatch(item['raw_source_id'] or '')}
    require(pools['Vript'] == set(public['vript']) and len(pools['Vript']) == 828, 'Vript crosscheck')
    require(len(pools['old_development']) == 596 and len(pools['OpenVid_cal']) == 1004
            and len(pools['expansion']) == 1500, 'Historical source counts')
    inventory = json.loads(verified(*LEDGERS['OpenVidHD']))
    members = [member for part in inventory for group in part.values() for member in group]
    require(len(members) == 433523, 'OpenVidHD index')
    return pools, set(members)


def check_external(public, pools):
    ext = public['external']
    previous = {}
    for family, (folder, digest) in PAST.items():
        records = [path.read_bytes() for path in sorted(Path(folder).glob('*.json'))]
        require(len(records) == 100 and sha256(b''.join(records)).hexdigest() == digest, family)
        items = list(map(json.loads, records))
        archive = {sha256(Path(item['archive_member']).name.encode()).hexdigest() for item in items}
        previous[family] = dict(rows=len(records), name_hits=len(archive.intersection(ext['name_hashes'][family])))
        if family == 'hd_vg_130m':
            pools['HDVG_unverified'] = {row['origin_id_candidate'] for row in items
                                        if KEY.fullmatch(row['origin_id_candidate'])}
    return previous


def tally(ids, names, splits):
    return dict(keys=len(ids), rows=sum(len(names[source]) for source in ids),
                train_only=len(ids-splits['val']), val_only=len(ids-splits['train']),
                both=len(ids & splits['train'] & splits['val']))


def inventory(public):
    splits, names, prompts, summary = read_splits(public)
    prior, upstream = prior_keys(public)
    historical = check_external(public, prior)
    candidates = set(names) - splits['test']
    ledger = {}
    current = candidates.copy()
    for label, past in prior.items():
        removed = current & past
        current -= past
        ledger[label] = dict(historical_keys=len(past), train_val_overlap=len(set(names) & past),
                             after_test_overlap=len(candidates & past), additional_removed=len(removed), left=len(current))
    require(current == candidates - set.union(*prior.values()), 'Exclusion accounting')
    valid = {name for source in current for name in names[source]}
    supported = {source for source in current if names[source] & upstream}
    signature_groups = defaultdict(list)
    for role, entries in public['inventory'].items():
        for member, identity in entries.items():
            signature_groups[tuple(identity)].append((role, member))
    flags = [group for group in signature_groups.values() if len(group) > 1 and any(item[1] in valid for item in group)]
    collision = {NAME.fullmatch(member)[1] for group in flags for _, member in group}
    prompts_by_key = defaultdict(set)
    for member, prompt in prompts.items():
        if prompt:
            prompts_by_key[prompt].add(NAME.fullmatch(member)[1])
    repeated = {key for group in prompts_by_key.values() if len(group) > 1 for key in group}
    rows = []
    for source in sorted(current):
        files = names[source]
        rows.append(dict(key=source, splits=[part for part in ('train', 'val') if source in splits[part]],
                         members=sorted(files), in_openvidhd=sorted(files & upstream),
                         crc_size_alert=source in collision, shared_prompt_alert=source in repeated,
                         admitted=False, allocation=None))
    ext = public['external']
    outside = {}
    for pair, values in ext['keys'].items():
        keys = set(values)
        overlap = keys & set.union(*prior.values())
        unresolved = keys - overlap - splits['test'] - current
        outside[pair] = dict(**ext['groups'][pair], historical_key_alerts=len(overlap),
                             historical_row_alerts=sum(values[key] for key in overlap),
                             vs_Vript=len(keys & prior['Vript']), vs_HDVG=len(keys & prior['HDVG_unverified']),
                             also_official_test=len(keys & splits['test']), also_same_library=len(keys & current),
                             residual_key_ceiling=len(unresolved), admitted=0)
    counts = Counter(len(names[source]) for source in current)
    result = dict(branch='snn/retention-b', public_index_sha256=PUBLIC, official=public['splits'],
                  catalog=public['archives'], host=public['host'], prior=LEDGERS, old_key_ledger_sha256=OLD,
                  vript_local_sha256=public['vript_sha256'], split=summary, train_val=tally(set(names), names, splits),
                  excluded_official_test=tally(set(names) & splits['test'], names, splits),
                  after_test=tally(candidates, names, splits), exclusions=ledger, ceiling=tally(current, names, splits),
                  openvidhd_support=dict(keys=len(supported), exact_files=len(valid & upstream)),
                  signature_alerts=dict(groups=len(flags), source_keys=len(current & collision)),
                  shared_normalized_prompt_alerts=len(current & repeated), blank_prompts=sum(not prompts[key] for key in valid),
                  cluster_sizes=dict(sorted(counts.items())), external_version=ext['receipts'], external=outside,
                  prior_external_inputs=PAST, prior_external_names=historical,
                  external_key_cross_alerts=len(set(ext['keys']['Pair1']).intersection(ext['keys']['Pair2'])),
                  accepted=dict(training=0, calibration=0, replication=0, final=0), media_opened=0,
                  applied_allocation=False, independent_panel_opened=False)
    return rows, result


def main(mode):
    require(mode in ('--export', '--verify') and Path.cwd() == Path('/root/autodl-tmp/cvpr27')
            and HERE.parent == Path.cwd()/'runs/snn_ab_20261213_v1/opt_b/retention_b_v1/f0678ffcdd1d157044202b0a32094844af532ec5'
            and re.fullmatch('materials-[0-9a-f]{40}', HERE.name), 'Private inventory path')
    require(shutil.disk_usage(HERE).free >= 47244640256, 'Capacity stop; notify user')
    raw = gzip.decompress((HERE/'public.json.gz').read_bytes())
    require(sha256(raw).hexdigest() == PUBLIC, 'Unregistered public metadata')
    rows, result = inventory(json.loads(raw))
    records = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode()
    result.update(commit=HERE.name.removeprefix('materials-'), code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  cloud_unassigned_jsonl_sha256=sha256(records).hexdigest())
    receipt = (json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode()
    target = HERE/'unassigned.jsonl.gz'
    output = HERE/'materials.json'
    if mode == '--export':
        with target.open('xb') as handle:
            handle.write(gzip.compress(records, mtime=0))
        with output.open('xb') as handle:
            handle.write(receipt)
    require(gzip.decompress(target.read_bytes()) == records and output.read_bytes() == receipt, 'Recount drift')
    print(mode, result['ceiling'], result['accepted'], sha256(receipt).hexdigest())


if __name__ == '__main__':
    main(sys.argv[1])
