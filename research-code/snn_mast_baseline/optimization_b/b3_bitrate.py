"""Read the first video stream bitrate of the registered original cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from time import perf_counter

from b3_data import QUALIFICATION, bitrate, context, frozen_inputs, report
from readout import require, sha
import torch

QUALIFICATION_SHA = '2a40889a8dddc9283363992466d2786a9b41ead723f82518335708371905f622'


def original_indices(frozen, identities, masks):
    train = [index for index, row in enumerate(frozen['rows']) if row['split'] == 'train']
    dev_indices, dev_order = (part['development_test'] for part in identities[:2])
    development = sorted(set().union(*(dev_indices[dev_order[:, mask]].ravel() for mask in masks.values())))
    require(len(train) == 1197 and len(development) == 2979, 'Unexpected bitrate scope')
    return {'old399': train, 'dev_union': development}


def main(root):
    started = perf_counter()
    cfg, key = context(root)
    frozen, identities, masks, panels = frozen_inputs(root, cfg)
    require(sha(QUALIFICATION) == QUALIFICATION_SHA, 'Frozen qualification identity')
    ledger = {}
    with QUALIFICATION.open() as source:
        for row in map(json.loads, source):
            if row['eligible']:
                require(row['sample_id'] not in ledger, 'Duplicate qualification sample ID')
                ledger[row['sample_id']] = row
    values, unavailable, coverage = {}, {}, {}
    for name, indices in original_indices(frozen, identities, masks).items():
        known = Counter()
        for position, index in enumerate(indices, 1):
            expected = frozen['rows'][index]
            sample = expected['sample_id']
            qualified = ledger[sample]
            require(sample not in values and all(expected[field] == qualified[field]
                    for field in ('split', 'ancestor_id', 'archive_role', 'label', 'expected_sha256')),
                    'Original bitrate row identity')
            try:
                value = bitrate(qualified['path'])
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                value = None
                unavailable[sample] = type(error).__name__
            if value is None:
                unavailable.setdefault(sample, 'stream bitrate absent')
            else:
                known[expected['archive_role']] += 1
            values[sample] = value
            if position % 300 == 0:
                print(name, position, flush=True)
        coverage[name] = dict(total=len(indices), known_by_role=known)
    version = subprocess.check_output(['ffprobe', '-version'], text=True, timeout=30).splitlines()[0]
    report(root / 'original-bitrate.json', dict(**key, panels=panels, qualification_sha256=QUALIFICATION_SHA,
           ffprobe=version, coverage=coverage, values=values, unavailable=unavailable,
           wall_seconds=perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    main(parser.parse_args().root)
