"""Score B4 seven-channel grids in small batches with an exported CPU head."""
import argparse
import json
from pathlib import Path

import numpy as np

from event_lag import detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=Path, help='float .npy [N,8,7,14,14] in B4 order')
    parser.add_argument('--head', required=True, help='training source and method, e.g. W_amplitude')
    path = Path(__file__).resolve().parents[2] / 'research/records/2026-12-20-transfer/input_result.json'
    parser.add_argument('--weights', type=Path, default=path)
    args = parser.parse_args()
    heads = json.loads(args.weights.read_text(encoding='utf8'))['heads']
    if args.head not in heads:
        parser.error('Allowed heads: ' + ', '.join(sorted(heads)))
    model = heads[args.head]
    grids = np.load(args.grid, allow_pickle=False, mmap_mode='r')
    if grids.ndim != 5 or grids.shape[1:] != (8, 7, 14, 14) or grids.dtype.kind != 'f' or not len(grids):
        parser.error('Expected a non-empty floating point [N,8,7,14,14] tensor')
    for start in range(0, len(grids), 32):
        scores, flags = detect(grids[start:start+32], model)
        for i, (s, flag) in enumerate(zip(scores, flags), start):
            print(json.dumps(dict(row=i, head=args.head, score=float(s),
                                  cutoff=model['cutoff'], above_cutoff=bool(flag)), allow_nan=False))


if __name__ == '__main__':
    main()
