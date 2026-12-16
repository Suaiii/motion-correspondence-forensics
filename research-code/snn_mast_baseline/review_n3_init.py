"""Read-only CPU check of N3 training assets and the archived B4 constructor.

Run with python -B on the project host. No detector inference or data export.
The manifest and cached metadata are checked separately from the video bytes.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path('/root/autodl-tmp/cvpr27')
N3 = ROOT / 'runs/r016_training_20261201/n3'
OLD = ROOT / 'runs/r016_temporal_20261210/independent_long_seed17_v1'
B4 = ROOT / 'runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1'
TRAINER = B4 / 'frozen-trainer'
DENSE = ROOT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def scale_record(folder, arms):
    """Check both actual source lines before interpreting the logged scale."""
    init = folder / 'train_temporal.py'
    model = folder / 'model.py'
    init_lines = init.read_text().splitlines()
    model_lines = model.read_text().splitlines()
    assert 'FACTORIAL_ARMS = ("i0d0", "i0d1", "i1d0", "i1d1")' in init_lines
    assert '    factorial = arm in FACTORIAL_ARMS' in init_lines
    rule = 'block_scale=scale if arm == "scaled" or factorial else 1.0,'
    scale_line = [s.strip() for s in init_lines].index(rule) + 1
    mult_line = model_lines.index('        value = value * self.block_scale') + 1
    assert model_lines[mult_line - 2] == '    def activate_block(self, value):'
    assert '        return self.activate(value)' in model_lines[mult_line:mult_line+8]
    assert 'value.clamp(0, 4) / 4' in model.read_text()
    return dict(root=str(folder.relative_to(ROOT)), train_temporal_sha256=sha(init),
                model_sha256=sha(model), scale_selection_line=scale_line,
                block_multiply_line=mult_line, logged_scale=arms,
                effective_block_scale={a: v if a in ('scaled', 'i1d0', 'i1d1') else 1.0
                                       for a, v in arms.items()})


def check_media(row):
    path = Path(row['path'])
    if not path.is_file():
        return 'absent'
    return 'matched' if sha(path) == row['expected_sha256'] else 'mismatched'


def main():
    if not __debug__:
        raise ValueError('Assertions must be enabled')
    manifest = N3/'manifest.jsonl'
    assert sha(manifest) == '0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838'
    n3 = torch.load(N3/'features.pt', map_location='cpu', mmap=True, weights_only=True)
    current = torch.load(DENSE, map_location='cpu', mmap=True, weights_only=True)
    rows = [json.loads(s) for s in manifest.open()]
    assert len(rows) == len(n3['rows']) == 38044
    assert all(all(a[k] == b[k] for k in ('sample_id', 'ancestor_id', 'split', 'label', 'expected_sha256'))
               for a, b in zip(rows, n3['rows']))
    train = [r for r in n3['rows'] if r['split'] == 'train']
    assert len(train) == 19560 and all(r['sampling_policy'] == 'matched_3fps' for r in train)
    assert all(r['video_sha256'] == r['expected_sha256'] for r in train)
    assert all(len(r['pts_seconds']) == 8 and r['repeated_frames'] == 4 for r in train)
    source_counts = Counter(r['real_source'] or r['generator'] for r in train)
    n3_times = Counter(len(set(map(Fraction, r['pts_seconds']))) for r in train)
    ctr = [r for r in current['rows'] if r['split'] == 'train']
    assert len(ctr) == 1197 and current['source']['exact_grid']
    dense_times = Counter(len(set(r['dense_pts'])) for r in ctr)
    assert n3['source']['weight_sha256'] == current['source']['xclip_weight_sha256']
    meta = ('sample_id', 'ancestor_id', 'expected_sha256')
    keys = {k: {r[k] for r in train} for k in meta}
    overlaps = {sp: {k: len(keys[k] & {r[k] for r in current['rows'] if r['split'] == sp})
                     for k in meta} for sp in ('train', 'calibration', 'development_test')}
    config_path = B4/'research/records/2026-12-04-snn-propagation/optimization-b/B4_CONFIG.json'
    assert sha(config_path) == '131140ff005b8bb8a7f1f6893de21e992f2aba83a8d6a30a81022d19a5957089'
    cfg = json.loads(config_path.read_text())
    recipe = TRAINER/'OVERNIGHT_TRAIN_CONFIG_20261213.json'
    assert sha(recipe) == cfg['train_config_sha256']
    b4_code = B4/'research-code/snn_mast_baseline/optimization_b'
    assert "make_scoring_model(arm, frozen, recipe['scale']" in (b4_code/'b3_train.py').read_text()
    assert 'model = new_model(cfg, recipe, frozen, seed, arm)' in (b4_code/'b4_train.py').read_text()
    scale = json.loads(recipe.read_text())['scale']
    cache_sha = sha(N3/'features.pt')
    weights = {}
    for arm, expected in [('scaled', '6c552480dd5621f0c87ecbde5d423243dac37945dab28b5203712cbfc60649a4'),
                          ('atan', '664411a67ebb2092ffe7ca98bb5ac28cd3a160c86105f768a901676410e8863b'),
                          ('continuous', 'ceeb7d5cab867b1c53785085acf02b9cc3748c5009b2f965bd8d1ec77227059b')]:
        record = OLD/arm/(arm+'.json')
        w = OLD/arm/(arm+'.pt')
        details = json.loads(record.read_text())
        assert details['arm'] == arm and details['cache_sha256'] == cache_sha
        assert details['train_n'] == len(train) and sha(w) == expected
        weights[arm] = dict(path=str(w.relative_to(ROOT)), sha256=expected, receipt_sha256=sha(record),
                            **{k:details[k] for k in ('seed','updates','scale','readout','bypass_transform',
                                                      'block_output_scale','block_qkv_scale','block_offset')})
    n3_constructor = scale_record(OLD, {arm:v['scale'] for arm,v in weights.items()})
    b4_constructor = scale_record(TRAINER, {arm:scale for arm in ('i1d1','i1d0')})
    with ThreadPoolExecutor(max_workers=3) as workers:
        files = Counter(workers.map(check_media, train))
    result = dict(n3_manifest_sha256=sha(manifest), n3_features_sha256=cache_sha,
                  n3_manifest_vs_cache_metadata_rows=len(rows), n3_training_sources=source_counts,
                  n3_training_unique={k:len(v) for k,v in keys.items()}, n3_training_file_sha256=files,
                  n3_training_distinct_sample_times=n3_times, n3_sampling='matched_3fps',
                  b4_training_distinct_dense_pts=dense_times, b4_sampling=current['source']['sampling'],
                  common_xclip_weight_sha256=n3['source']['weight_sha256'],
                  residual_shapes=[list(d['residual'].shape) for d in (n3, current)],
                  n3_train_overlap_with_full_current_metadata=overlaps,
                  n3_weights=weights, n3_constructor=n3_constructor, b4_constructor=b4_constructor,
                  b4_recipe_sha256=sha(recipe), b4_config_sha256=sha(config_path),
                  excluded_checks=['content near duplicates', 'feature extraction replay',
                                   'transfer efficacy', 'matched pretraining contrast'])
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
