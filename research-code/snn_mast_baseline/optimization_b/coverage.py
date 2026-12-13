"""Qualify the 88 existing training candidates after a negative B1 result."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import re
import sys
import time

from audit_inputs import N2_WINDOWS, ROLES, SPLITS, by_ancestor, hashes, jsonl, overlap, role_of
from content_screen import contact, flag_matches, signature
from panels import V2, derive
from readout import CACHE, load_config, read_json, require, sha, write_json
import numpy as np

FINGERPRINT_SHA = '29c2e439994f7511a72f0d7595d614696c366c19e4139234a7876731e01f1396'


def pool(root, frozen):
    evidence = read_json(root / 'B2_INTAKE.json')['inputs']
    files = [N2_WINDOWS, *(SPLITS / f'Split_{part}.jsonl' for part in ('train', 'val'))]
    for path in files:
        require(sha(path) == evidence[str(path)], f'Coverage source changed: {path}')
    pattern = re.compile(r'([A-Za-z0-9_-]{11})_\d+_\d+to\d+\.mp4')
    official_excluded = {match[1] for path in files[1:] for row in jsonl(path)
                         if (match := pattern.fullmatch(row['Video_id']))}
    training = by_ancestor([row for row in jsonl(N2_WINDOWS) if row['split'] == 'train'])
    groups = {key: rows for key, rows in training.items() if key not in official_excluded}
    reference = by_ancestor(frozen)
    require(len(training) == 105 and len(groups) == 88 and overlap(groups, reference) == {'source_ids': 0, 'exact_sha_ancestors': 0}, 'Unexpected coverage cohort')
    for rows in groups.values():
        require(len(rows) == 3 and {role_of(row) for row in rows} == ROLES, 'Incomplete coverage triplet')
    return groups


def check(config, root, evidence_dir):
    import torch
    from cache_native_pairs import normalize

    start = time.monotonic()
    cfg = load_config(config)
    primary = read_json(root / 'results-989.json')
    sensitivity = read_json(root / 'results-993.json')
    require((root / 'rest.queue.exit').read_text().strip() == '0' and
            primary['config_sha256'] == sensitivity['config_sha256'] == sha(config), 'B1 is not complete')
    require(not (primary['space_readout_pass'] and primary['original_reference_pass']), 'B1 passed its main decision gates')
    require(not (root / 'coverage-candidates.json').exists() and sha(CACHE) == cfg['cache_sha256'], 'Coverage output or cache identity')
    torch.set_num_threads(1)
    frozen = torch.load(CACHE, weights_only=True, map_location='cpu', mmap=True)
    _, _, retained, _ = derive(frozen, cfg)
    groups = pool(evidence_dir, frozen['rows'])
    old_fingerprints = V2 / 'fingerprints.npy'
    require(sha(old_fingerprints) == FINGERPRINT_SHA, 'V2 fingerprint identity')
    fingerprints = np.load(old_fingerprints, allow_pickle=False)
    require(fingerprints.shape == (len(retained), 5, 4), 'V2 fingerprint shape')
    included_ids = {row['sample_id'] for row in retained}
    omitted = [row for row in frozen['rows'] if row['sample_id'] not in included_ids]
    require(len(omitted) == 12, 'Unexpected v2 omissions')
    reference = retained + omitted
    fingerprints = np.concatenate((fingerprints, np.stack([signature(row)[0] for row in omitted])))
    flat = [(ancestor, clip) for ancestor, clips in sorted(groups.items()) for clip in clips]
    vector, failures, native_pass, digest_map = {}, [], Counter(), {}
    for number, (ancestor, clip) in enumerate(flat):
        try:
            require(sha(Path(clip['path'])) == clip['expected_sha256'], 'Candidate byte identity')
            vector[number] = signature(clip)[0]
            for digest in hashes(clip):
                digest_map.setdefault(digest, set()).add(ancestor)
        except Exception as error:
            failures.append(dict(ancestor=ancestor, role=role_of(clip), phase='fingerprint', reason=str(error)))
            continue
        try:
            require(clip['eligible'], 'Archived native PTS audit failed')
            normalize(clip, exact_grid=True)
            native_pass[ancestor] += 1
        except Exception as error:
            failures.append(dict(ancestor=ancestor, role=role_of(clip), phase='native_8hz', reason=str(error)))
        if (number + 1) % 60 == 0:
            print('coverage clips', number + 1, flush=True)

    pairs = []
    for index, pattern in vector.items():
        ancestor, clip = flat[index]
        hits = flag_matches(pattern, fingerprints)
        for match in np.flatnonzero(hits >= 4):
            against = reference[match]
            pairs.append(dict(number=len(pairs) + 1, kind='cross_pool', affected=[ancestor],
                              sample_ids=[clip['sample_id'], against['sample_id']], reference_split=against['split'], match_positions=int(hits[match])))
            contact(root, pairs[-1]['number'], clip, against)
    vertices = list(vector)
    internal_tests = 0
    for offset, index in enumerate(vertices):
        ancestor, clip = flat[index]
        right = [other for other in vertices[offset + 1:] if flat[other][0] != ancestor]
        if not right:
            continue
        internal_tests += len(right)
        hits = flag_matches(vector[index], np.stack([vector[other] for other in right]))
        for match in np.flatnonzero(hits >= 4):
            other, against = flat[right[match]]
            pairs.append(dict(number=len(pairs) + 1, kind='within_candidates', affected=[ancestor, other],
                              sample_ids=[clip['sample_id'], against['sample_id']], match_positions=int(hits[match])))
            contact(root, pairs[-1]['number'], clip, against)
    exact = sorted(set().union(*(values for values in digest_map.values() if len(values) > 1)))
    eligible_native = sorted(key for key, passes in native_pass.items() if passes == 3)
    write_json(root / 'coverage-candidates.json', dict(config_sha256=sha(config), attempted_groups=len(groups),
               primary_results_sha256=sha(root / 'results-989.json'), existing_fingerprints_sha256=FINGERPRINT_SHA,
               candidate_rows=len(flat), candidate_fingerprints=len(vector), comparison_counts=dict(
                   cross_pool=len(vector) * len(reference), within_candidates=internal_tests),
               exact_cross_pool_groups=0, exact_within_candidate_ancestors=exact,
               native_qualified_ancestors=eligible_native, failures=failures, pairs=pairs,
               cpu_wall_seconds=time.monotonic() - start))


if __name__ == '__main__':
    check(*(Path(arg) for arg in sys.argv[1:]))
