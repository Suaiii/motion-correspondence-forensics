"""Reusable fixed-frequency control. The hard counts must come from the paired training run."""

from collections import Counter
from hashlib import sha256
import json

import torch

from b10_selection import digest
from b11_flow import assign, change_identity, require
from b11_verify import check_assignment


def canonical(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def construct(seed, source, arm, schedule_data, counts, hashes):
    batches, exposure = schedule_data['batches'], schedule_data['exposure']
    ids = sorted(exposure)
    require(arm in ('i1d1', 'i1d0') and len(batches) == 612 and len(ids) == 399
            and sum(map(len, batches)) == 38560 and Counter(exposure.values()) == {48: 271, 49: 128},
            'Unexpected training schedule')
    receivers, target = change_identity(exposure, counts['hard'], seed, source)
    return dict(seed=seed, source=source, arm=arm, ledger=schedule_data['ledger'], selection_sha256=hashes,
                row_sha256=digest(ids), batch_sha256=[digest(batch) for batch in batches],
                hard=[counts['hard'][row] for row in ids], random=[counts['random'][row] for row in ids],
                receivers=[receivers[row] for row in ids], target=[target[row] for row in ids],
                positive=assign(batches, counts['hard']), matched=assign(batches, target))


def matched_positions(plan, step, global_rows):
    """Training adapter: one-based step and the entire ordered batch of global row IDs."""
    require(not plan['matched']['deficit'] and plan['matched']['flow'] == 1224 and type(step) is int
            and 1 <= step <= 612 and plan['batch_sha256'][step - 1] == digest(global_rows), 'M batch mismatch')
    positions = plan['matched']['slots'][step - 1]
    require(len(positions) == len(set(positions)) == 2 and all(type(position) is int and 0 <= position < len(global_rows)
                                                              for position in positions), 'M slot mismatch')
    return torch.tensor(positions, dtype=torch.long)


def audit(seed, source, arm, schedule_data, counts, hashes, plan):
    batches, exposure = schedule_data['batches'], schedule_data['exposure']
    ids = sorted(exposure)
    require((seed, source, arm) == (plan['seed'], plan['source'], plan['arm']) and plan['row_sha256'] == digest(ids)
            and plan['ledger'] == schedule_data['ledger'] and plan['selection_sha256'] == hashes
            and plan['batch_sha256'] == [digest(batch) for batch in batches] and all(
                plan[key] == [counts[key][row] for row in ids] for key in ('hard', 'random')), 'Control provenance')
    fixed, capacity = check_assignment(seed, source, batches, exposure, counts['hard'], plan)
    matched = plan['matched']
    if not matched['deficit']:
        for step, batch in enumerate(batches, 1):
            matched_positions(plan, step, batch)
    slots = matched['slots']
    frequencies = sorted(plan['target'], reverse=True)
    cut = matched['cut']
    return dict(feasible=capacity == 1224, flow=capacity, deficit=matched['deficit'],
                hard_witness_flow=plan['positive']['flow'], fixed48=fixed['48'], fixed49=fixed['49'],
                unchanged_counts=sum(left == right for left, right in zip(plan['hard'], plan['target'])),
                unfilled_steps=sum(len(pair) != 2 for pair in slots),
                source_cut_rows=len(cut['rows']) if cut else None, source_cut_steps=len(cut['steps']) if cut else None,
                source_cut_slots=len(cut['slots']) if cut else None, cut_capacity=capacity if cut else None,
                unique=sum(value > 0 for value in frequencies), top10=sum(frequencies[:10])/1224,
                hhi=sum(value**2 for value in frequencies)/1224**2,
                mapping_sha256=digest(plan['receivers']), target_sha256=digest(plan['target']),
                slots_sha256=sha256(canonical(slots)).hexdigest(),
                hard_sha256=hashes['hard'], random_sha256=hashes['random'])
