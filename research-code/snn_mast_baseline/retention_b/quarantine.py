"""Conservatively withhold whole source keys on directory or repeated-text alerts."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from materials import PUBLIC, SPLITS, require, verified


HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'materials-46a16c40db0765c9d693cf6a5e8d3a42a77d7d23'
SUMMARY = 'badbd90f1a6f0d2d8c3fdb7bb321977b68398fee1c456014a780e5a1f1638ba5'
BLOCKS = '71b3ac5313831f6176f021591fa1c0d5a664125eac5fe3d1f3cdd3b2d9b6c813'


def census(rows, public, blocked):
    sources = {row['key']:row for row in rows}
    members = {leaf:row['key'] for row in rows for leaf in row['members']}
    require(len(sources) == len(rows) == 14962 and len(members) == 16330 and
            all(not row['admitted'] and row['allocation'] is None for row in rows), 'Candidate binding')
    require(blocked['public'] == PUBLIC, 'Public catalog binding')
    alerts = defaultdict(set)
    stats = {}
    for role, entries in public['inventory'].items():
        buckets = defaultdict(list)
        for name, signature in entries.items():
            buckets[tuple(signature)].append(name)
        groups = [names for names in buckets.values() if len(names) > 1 and any(name in members for name in names)]
        repeated = {name for names in groups for name in names if name in members}
        prior = set(blocked['matches'][role]) & members.keys()
        for label, hits in [('train_val', repeated), ('official_test', prior)]:
            for name in hits:
                alerts[members[name]].add(label)
        stats[role] = dict(same_signature_groups=len(groups), size_histogram=dict(sorted(Counter(map(len, groups)).items())),
                           touches_previously_excluded=sum(any(name not in members for name in group) for group in groups),
                           within_train_val_rows=len(repeated), within_train_val_keys=len({members[name] for name in repeated}),
                           test_alerts_before_exclusions=len(blocked['matches'][role]),
                           test_alert_rows=len(prior), test_alert_keys=len({members[name] for name in prior}))
    prompt_members = defaultdict(set)
    for part in ('train', 'val'):
        raw = verified(SPLITS/f'Split_{part}.jsonl', public['splits'][part]['sha256'])
        for entry in map(json.loads, raw.splitlines()):
            name = entry['Video_id']
            if name in public['inventory']['real']:
                prompt_members[' '.join(entry['Video_Prompts'].casefold().split())].add(name[:11])
    for prompt, keys in prompt_members.items():
        if prompt and len(keys) > 1:
            for key in keys & sources.keys():
                alerts[key].add('same_prompt')
    for key, row in sources.items():
        tags = alerts.get(key, set())
        require(row['crc_size_alert'] == ('train_val' in tags) and
                row['shared_prompt_alert'] == ('same_prompt' in tags), 'Inconsistent flag')
    clean = [row for row in rows if row['key'] not in alerts]
    retained = {member for row in clean for member in row['members']}
    require(all(leaf[:11] == key for leaf, key in members.items()) and
            all(retained.isdisjoint(excluded) for excluded in blocked['matches'].values()), 'Residual alert')
    strata = Counter('+'.join(row['splits']) for row in clean)
    report = dict(role_alerts=stats, alert_combinations=dict(Counter('+'.join(sorted(tags)) for tags in alerts.values())),
                  withheld_keys=len(alerts), withheld_rows=len(members)-len(retained), metadata_remaining_keys=len(clean),
                  metadata_remaining_rows=len(retained), strata=dict(strata),
                  cluster_sizes=dict(sorted(Counter(len(row['members']) for row in clean).items())),
                  independent_content_clusters=None, native_common_format=None, admitted_keys=0)
    return clean, report


def main(mode):
    require(mode in ('--export', '--verify') and HERE.name.startswith('quarantine-') and len(HERE.name) == 51
            and HERE.parent == Path.cwd()/'runs/snn_ab_20261213_v1/opt_b/retention_b_v1/f0678ffcdd1d157044202b0a32094844af532ec5',
            'Private inventory root')
    require(shutil.disk_usage(HERE).free >= 47244640256, 'Capacity stop; notify user')
    initial = json.loads(verified(BASE/'materials.json', SUMMARY))
    previous = gzip.decompress((BASE/'unassigned.jsonl.gz').read_bytes())
    raw = gzip.decompress((BASE/'public.json.gz').read_bytes())
    require(sha256(previous).hexdigest() == initial['cloud_unassigned_jsonl_sha256']
            and sha256(raw).hexdigest() == PUBLIC, 'Base inventory changed')
    blocks = json.loads(verified(HERE/'blocked.json', BLOCKS))
    clean, report = census(list(map(json.loads, previous.splitlines())), json.loads(raw), blocks)
    listing = ''.join(json.dumps(row, sort_keys=True)+'\n' for row in clean).encode()
    report.update(commit=HERE.name.removeprefix('quarantine-'), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  materials_sha256=SUMMARY, blocks_sha256=BLOCKS, private_jsonl_sha256=sha256(listing).hexdigest())
    payload = (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()
    target = HERE/'metadata-only.jsonl.gz'
    receipt = HERE/'quarantine.json'
    if mode == '--export':
        with target.open('xb') as stream:
            stream.write(gzip.compress(listing, mtime=0))
        with receipt.open('xb') as stream:
            stream.write(payload)
    require(gzip.decompress(target.read_bytes()) == listing and receipt.read_bytes() == payload, 'Recount drift')
    print(mode, len(clean), sha256(payload).hexdigest())


if __name__ == '__main__':
    main(sys.argv[1])
