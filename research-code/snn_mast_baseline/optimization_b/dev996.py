"""Independently reproduce the DEV996 cohort and screen content before readout."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json

from readout import CACHE, SHARED, offsets, read_json, require, sha
import numpy as np

DEV = 'development_test'
CHECK = SHARED / 'checks/dev996_20261213_v1'


def hash_rows(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def clusters(keys):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    return {tuple(group) for group in groups.values() if len(group) > 1}


def cohort(frozen, cfg, rehash=False):
    rows = frozen['rows']
    control = cfg['dev996']
    qualification = CACHE.with_name('qualification.jsonl')
    for path, expected in ((qualification, control['qualification_sha256']), (CHECK / 'result.json', control['result_sha256']),
                           (CHECK / 'dev_indices.npy', control['index_file_sha256'])):
        require(sha(path) == expected, f'Control file identity: {path}')
    authority = read_json(CHECK / 'result.json')
    require(authority['commit'] == control['protocol_commit'] and authority['audit']['index_file_sha256'] == control['index_file_sha256'], 'Control result identity')
    ledger = [row for row in map(json.loads, qualification.read_text().splitlines()) if row['eligible']]
    lookup = {item['sample_id']: item for item in ledger}
    require(len(lookup) == len(ledger) == len(rows) == 4597 and set(lookup) == {row['sample_id'] for row in rows}, 'Eligibility identity')
    require(all(all(lookup[row['sample_id']].get(key) == value for key, value in row.items()) for row in rows), 'Eligibility/cache mapping')
    originals = {**cfg, 'rows': {**cfg['rows'], DEV: 3000}, 'ancestors': {**cfg['ancestors'], DEV: 1000}}
    idx, orders, labels = offsets(rows, originals, validate_content=False)
    duplicate = clusters(row['expected_sha256'] for row in rows)
    require(len(duplicate) == 4 and duplicate == clusters(tuple(row['dense_decoded_sha256']) for row in rows), 'Unexpected duplicate partition')
    if rehash:
        require(duplicate == clusters(hashlib.sha256(value.numpy().tobytes()).digest() for value in frozen['residual']), 'Cache residual duplicate partition')
    excluded = set()
    for group in duplicate:
        require({rows[index]['split'] for index in group} == {'train', DEV}
                and len({rows[index]['archive_role'] for index in group}) == 1, 'Unexpected collision role or split')
        for index in group:
            row = rows[index]
            if rehash:
                require(sha(Path(row['path'])) == row['expected_sha256'], 'Collision media identity')
            if row['split'] == DEV:
                excluded.add(row['ancestor_id'])
    unfiltered = idx[DEV]
    kept = np.array([rows[index]['ancestor_id'] not in excluded for index in unfiltered])
    selected = unfiltered[kept]
    registered = np.load(CHECK / 'dev_indices.npy', allow_pickle=False)
    require(registered.dtype.str == '<i8' and hash_rows(selected) == control['indices_le_i64']
            and np.array_equal(selected, registered) and unfiltered[~kept].tolist() == control['exclude_rows'], 'Frozen DEV996 indices')
    retained = [row for row in rows if row['ancestor_id'] not in excluded]
    _, clean, _ = offsets(retained, cfg)
    local = np.flatnonzero(kept)[clean[DEV]]
    mask = np.array([rows[index]['ancestor_id'] not in excluded for index in unfiltered[orders[DEV][0]]])
    require(np.array_equal(orders[DEV][:, mask], local), 'Ancestor-to-role mapping changed')
    require(len({rows[index]['expected_sha256'] for index in selected}) == len(selected), 'Retained development contains exact duplicates')
    return (idx, orders, labels), mask, retained
