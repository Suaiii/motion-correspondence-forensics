"""Independent recount of the A source vote archive. Run on the CPU host.

Usage: python -B review_retention.py /path/to/score-output-directory
Only aggregate observations are printed. No calibration, model or feature is fitted.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def count(mask):
    return int(mask.sum())


def compare(err, upc):
    # Axes: seed, training generator, arm, view, physical role, source.
    assert err.shape == (14, 2, 2, 2, 3, 989) and err.dtype == bool
    assert upc.shape == (3, 2, 2, 3, 3, 989) and upc.dtype == bool
    assert np.array_equal(upc[:, :, :, 0], err[:3, :, :, 1])
    report = {}
    for train, label in enumerate(('H_to_W', 'W_to_H')):
        role = 2 - train
        original, encoded = err[:, train, 0, :, role].transpose(1, 0, 2)
        seen = err[:, 1 - train, 0, 1, role]
        analog = err[:, train, 1, 1, role]
        held_votes = encoded.sum(axis=0)
        seen_votes = seen.sum(axis=0)
        majority = held_votes >= 8
        unanimous = held_votes == 14
        new = ~original & encoded
        orig3 = original[:3]
        direct, restored, control = upc[:, train, 0, :, role].transpose(1, 0, 2)
        fp_u, fp_p, fp_c = upc[:, train, 0, :, 0].transpose(1, 0, 2)
        found, lost = direct & ~restored, ~direct & restored
        report[label] = dict(
            paired_clips=989, calls=int(original.size),
            missed_both=count(original & encoded), new_misses=count(new),
            fixed=count(original & ~encoded), detected_both=count(~original & ~encoded),
            after_majority=count(majority), after_unanimous=count(unanimous),
            unanimous_both_views=count(unanimous & original.all(axis=0)),
            unanimous_both_arms=count(unanimous & analog.all(axis=0)),
            both_models_majority_miss=count(majority & (seen_votes >= 8)),
            unseen_miss_seen_hit=count(majority & (seen_votes <= 6)),
            unseen_miss_seen_tie=count(majority & (seen_votes == 7)),
            new_in_at_least_eight=count(new.sum(axis=0) >= 8),
            missed_after_three=count(direct), missed_after_p=count(restored),
            initial_new_three=count(~orig3 & direct),
            p_finds_original_misses=count(found & orig3),
            p_finds_new_misses=count(found & ~orig3),
            p_loses_original_misses=count(lost & orig3),
            p_loses_both_correct=count(lost & ~orig3),
            false_positives_u_p_c=list(map(count, (fp_u, fp_p, fp_c))),
            misses_u_p_c=list(map(count, (direct, restored, control))),
            p_fp_added=count(~fp_u & fp_p), p_fp_fixed=count(fp_u & ~fp_p))
    return report


def main(folder):
    receipt = json.loads((folder/'receipt.json').read_bytes())
    votes = folder/'ancestor_votes.npz'
    assert receipt['status'] == 'scores_verified' and receipt['per_clip_verified']
    assert receipt['n_ancestors'] == 989 and receipt['models'] == 56
    assert receipt['ar7_t0_chunks'] == 336 and receipt['shared_endpoints'] == 12
    assert hashlib.sha256(votes.read_bytes()).hexdigest() == receipt['votes_sha256']
    with np.load(votes, allow_pickle=False) as data:
        assert data['seeds'].tolist() == receipt['seeds']
        assert data['seeds'][:3].tolist() == [101, 103, 107]
        assert len(set(data['ancestors'].tolist())) == 989
        assert data['rows'].shape == (3, 989) and np.unique(data['rows']).size == 2967
        facts = compare(data['errors'], data['upc_errors'])
    # Independent counts, frozen before the other implementation was run.
    for key, expected in (
            ('missed_both', [10378, 10594]), ('new_misses', [507, 713]),
            ('after_unanimous', [526, 534]), ('unanimous_both_views', [493, 465]),
            ('unanimous_both_arms', [485, 492]), ('unseen_miss_seen_hit', [302, 213]),
            ('p_finds_new_misses', [10, 32]), ('p_loses_both_correct', [18, 31])):
        assert [row[key] for row in facts.values()] == expected, key
    print(json.dumps(dict(commit=receipt['commit'], votes_sha256=receipt['votes_sha256'],
                          results=facts), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
