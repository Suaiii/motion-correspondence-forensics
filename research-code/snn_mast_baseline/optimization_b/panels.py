"""Re-derive and verify the two registered B readout panels."""

from pathlib import Path

import numpy as np
from dev996 import CHECK, DEV, cohort, hash_rows
from readout import SHARED, read_json, require, sha

PANEL_ROOT = SHARED / 'checks/b_readout_panels_20261213_v1'
V2 = SHARED / 'opt_b/b1_dev996_20261213_v2'


def reference(cfg):
    path = PANEL_ROOT / 'reference.json'
    settings = cfg['panels']
    require(sha(path) == settings['reference_sha256'], 'Panel reference SHA-256')
    result = read_json(path)
    require(result['commit'] == settings['protocol_commit'] and result['paired_seeds'] == cfg['seeds'], 'Panel reference provenance')
    return result


def derive(frozen, cfg):
    identities, keep996, retained = cohort(frozen, cfg)
    indices, orders, _ = identities
    rows = frozen['rows']
    row_index = {row['sample_id']: index for index, row in enumerate(rows)}
    settings = cfg['panels']
    paths = (V2 / 'content-screen.json', V2 / 'content-candidates.json')
    for path, field in zip(paths, ('screen_sha256', 'candidates_sha256')):
        require(sha(path) == settings[field], f'Candidate receipt identity: {path}')
    report, candidates = (read_json(path) for path in paths)
    require(report['screen_exit'] == 0 and not report['readout_started']
            and report['screen_input_sha256'] == settings['candidates_sha256']
            and report['indices_le_i64'] == cfg['dev996']['indices_le_i64'], 'Candidate provenance')
    pairs = {pair['number']: pair for pair in candidates['candidates']}
    require(len(pairs) == len(candidates['candidates']) == 59, 'Unexpected candidate count')
    require(sorted(item['number'] for item in report['confirmed_pairs']) == settings['confirmed']
            and sorted(map(int, report['uncertain_pairs'])) == settings['uncertain'], 'Candidate IDs changed')
    input_ids = np.load(CHECK / 'dev_indices.npy', allow_pickle=False)
    pool996 = set(input_ids)
    evidence = reference(cfg)

    def excluded(kind, split, role, count):
        right, left = set(), set()
        for number in settings[kind]:
            pair = pairs[number]
            first, last = [row_index[key] for key in pair['samples']]
            require(pair['splits'] == [rows[first]['split'], rows[last]['split']] == [split, DEV]
                    and rows[first]['archive_role'] == rows[last]['archive_role'] == role and last in pool996, 'Candidate mapping')
            left.add(rows[first]['ancestor_id'])
            right.add(rows[last]['ancestor_id'])
        require(len(left) == 4 and len(right) == count, 'Candidate ancestor counts')
        return right

    confirmed = excluded('confirmed', 'calibration', 'real', 3)
    uncertain = excluded('uncertain', 'train', 'HunyuanVideo', 4)
    require(not (confirmed & uncertain), 'Non-disjoint candidate outcomes')
    masks, actual = {}, {}
    full = indices[DEV][orders[DEV]]
    for panel, excluded_ids in [('989', confirmed | uncertain), ('993', confirmed)]:
        expected = evidence['indices'][panel]
        path = PANEL_ROOT / expected['file']
        require(path.name == f'dev{panel}_indices.npy' and sha(path) == expected['sha256'], 'Panel index file identity')
        registered = np.load(path, allow_pickle=False)
        selected = np.array([index for index in input_ids if rows[index]['ancestor_id'] not in excluded_ids], dtype='<i8')
        require(registered.dtype.str == '<i8' and len(selected) == expected['rows'] == 3 * int(panel)
                and np.array_equal(selected, registered) and hash_rows(selected) == expected['le_i64'], 'Panel index bytes')
        masks[panel] = keep996 & np.array([rows[index]['ancestor_id'] not in excluded_ids for index in full[0]])
        require(np.array_equal(np.sort(full[:, masks[panel]].ravel()), selected), 'Role/ancestor score-axis mapping')
        actual[panel] = expected
    require(set(np.flatnonzero(masks['989'])) < set(np.flatnonzero(masks['993'])) < set(np.flatnonzero(keep996)), 'Panel nesting')
    return identities, masks, retained, actual
