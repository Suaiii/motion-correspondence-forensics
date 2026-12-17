"""Read-only controller audit. Run under cloud Python with -B and assertions enabled.

No detector, training, new sample selection, GPU use, contact sheets or screenshots.
The strict-chain comparison is a post-hoc diagnostic of the preregistered rule.
It never grants eligibility or changes either development panel.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path('/root/autodl-tmp/cvpr27')
OPT = ROOT / 'runs/snn_ab_20261213_v1/opt_b'
B4 = OPT / 'b4_cross_render_v1'
B7 = OPT / 'b7_n3_init_audit_v1'
SCREEN = B7 / 'attempt-2'
REPLAY = B7 / 'replay-v2'
CACHE = ROOT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache'
N3 = ROOT / 'runs/r016_training_20261201/n3'


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as src:
        yield from map(json.loads, src)


def rgb_and_pixels():
    import torch
    torch.set_num_threads(2)
    sources = {REPLAY / 'cache_native_pairs.py': 'aa84b53c157ef8e4c386845992a694a5c399d07aa4c74dda888e23b0aa81bfc3',
               REPLAY / 'audit_native_windows.py': '56799f5197d1e589e0d44936f2918d988848d7da67356fd0a12e2007e597d9f3',
               ROOT / 'research-code/snn_mast_baseline/features.py': '5feffed13ea8a1f5505fc25c71488edd74cd95d1962f11d71e62924568c0a641'}
    for path, expected in sources.items():
        assert sha(path) == expected, path.name
    sys.path[:0] = [str(REPLAY), str(ROOT / 'research-code/snn_mast_baseline')]
    from cache_native_pairs import normalize
    from features import decode, pixel_residual
    fixed = read(SCREEN / 'fixed-assets.json')
    device = dict(map_location='cpu', weights_only=True, mmap=True)
    dense = torch.load(CACHE / 'dense.pt', **device)
    old = torch.load(N3 / 'features.pt', **device)
    assert sha(CACHE / 'dense.pt') == fixed['current']['cache_sha256']
    assert sha(N3 / 'features.pt') == fixed['n3']['features_sha256']
    prepared = {}
    for path in sorted((B4 / 'chunks').glob('*/prepared.json')):
        part = read(path)
        for row in part['rows']:
            assert row['sample_id'] not in prepared
            prepared[row['sample_id']] = row, int(path.parent.name)
    saved = read(REPLAY / 'input-diagnostic.json')
    residuals = {v['sample_id']: v for v in saved['results']}
    qualified = {row['sample_id']: row for row in lines(CACHE / 'qualification.jsonl') if row.get('eligible')}
    selected = set()
    out = {}
    for name, data, roles in [('N3', old, ['kinetics400', 'pika']), ('B4', dense, ['real', 'HunyuanVideo', 'Wan2.1'])]:
        samples = defaultdict(list)
        for idx, row in enumerate(data['rows']):
            if row['split'] != 'train' or row.get('condition', 'original') != 'original':
                continue
            role = (row['real_source'] or row['generator']) if name == 'N3' else row['archive_role']
            samples[role].append((hashlib.sha256(('B7-input-v1|' + row['sample_id']).encode()).digest(), idx))
        assert set(samples) == set(roles)
        maxima, rgb_match, chunk_numbers, pts_match = [], 0, [], 0
        for role in roles:
            for _, idx in sorted(samples[role])[:3]:
                row = data['rows'][idx]
                sid = row['sample_id']
                selected.add(sid)
                assert sha(Path(row['path'])) == row['expected_sha256']
                if name == 'N3':
                    pixels, pts = decode(row['path'], match_three_fps=True)
                    assert pts == row['pts_seconds'] and len(set(pts)) == 4
                else:
                    record, number = prepared[sid]
                    chunk_numbers.append(number)
                    assert record['row'] == idx and record['media_sha256'] == row['expected_sha256']
                    assert record['native_pts'] == row['dense_pts'] == qualified[sid]['dense_pts']
                    assert record['label'] == row['label'] and record['role'] == role
                    pixels = normalize(qualified[sid], exact_grid=True)
                    digest = hashlib.sha256(pixels.contiguous().numpy().tobytes()).hexdigest()
                    rgb_match += digest == record['original_rgb_sha256']
                pts_match += 1
                replay = pixel_residual(pixels[None])[0]
                maximum = float((replay - data['residual'][idx, :, :5]).abs().max())
                maxima.append(maximum)
                assert residuals[sid]['pool'] == name and residuals[sid]['pts_equal']
        row_out = dict(n=len(maxima), pts_checks=pts_match, cpu_max_abs=max(maxima),
                       cpu_over_1e_6=sum(x > 1e-6 for x in maxima),
                       saved_errors_reproduced=sorted(maxima) == sorted(x['max_abs'] for x in saved['results'] if x['pool'] == name))
        if name == 'B4':
            chunk0 = read(B4 / 'chunks/0000/complete.json')
            row_out.update(original_rgb_sha_matches=rgb_match, prepared_rows=len(prepared),
                           selected_in_chunk0=chunk_numbers.count(0), chunk0_n=len(chunk0['rows']),
                           chunk0_archived_replay=chunk0['original_replay'])
        out[name] = row_out
    assert selected == set(residuals)
    out['missing_signature_split'] = [r['split'] for r in dense['rows'] if r['sample_id'] in read(REPLAY / 'screen-controls.json')['missing_current_signatures']]
    out['negative_controls_archived'] = saved['negative_controls']
    out['producer_hashes'] = {p.name: h for p, h in sources.items()}
    out['gpu_features_recomputed'] = False
    return out


def verify_receipts():
    manifest = REPLAY / 'EVIDENCE.sha256'
    assert sha(manifest) == 'efb5d22eafcb45a95f8a4a9ea47f0895f2572e0f69fbad6c1e40a9e15970d774'
    entries = manifest.read_text().splitlines()
    for line in entries:
        digest, name = line.split()
        assert sha(B7 / name) == digest, name
    fixed = read(SCREEN / 'fixed-assets.json')
    initial = read(B7 / 'initialization-replay.json')
    weight = fixed['initialization']
    assert sha(ROOT / weight['path']) == initial['source_weight_sha256'] == weight['sha256']
    assert not initial['weights_updated'] and not initial['detector_scores_computed']
    records = initial['results']
    assert len(records) == 6
    assert {(r['arm'], r['seed']) for r in records} == {(a, s) for a in ['i1d0', 'i1d1'] for s in [101, 103, 107]}
    for r in records:
        assert r['scale'] == 2 and r['temporal_tensor_count'] == len(r['key_checks']) == 117
        assert r['bn_buffers_loaded_with_backbone'] and r['temporal_output_finite']
        assert not any(r[k] for k in ['auxiliary_head_loaded', 'classifier_loaded', 'optimizer_loaded', 'eval_bn_update'])
        assert r['key_checks'] == records[0]['key_checks'] and r['temporal_output_std'] > 0
        assert all(x['std'] > 0 for x in r['layers']) and len(r['layers']) == 8
        assert all(x['head_initial_sha256'] == r['head_initial_sha256'] for x in records if x['seed'] == r['seed'])
    return dict(manifest_sha256=sha(manifest), entries_verified=len(entries),
                screen_controls_sha256=sha(REPLAY / 'b7_screen_controls.py'),
                archived_initialization_configs=len(records), matching_backbone_tensors=117,
                initialization_independently_forwarded=False, weight_sha256=weight['sha256'])


def chain_tests(pts_a, pts_b, mask):
    """Compare all-hits-in-bin to existence of a strictly increasing triple."""
    import numpy as np
    delta = pts_a[:, None] - pts_b[None, :]
    bins = np.round(2 * delta)
    legacy = 0
    for group in np.unique(bins[mask]):
        i, j = np.where(mask & (bins == group))
        if len(i) >= 3 and np.ptp(pts_a[i]) <= 1.5 and np.ptp(pts_b[j]) <= 1.5 and np.ptp(delta[i, j]) <= .5:
            legacy = max(legacy, len(i))
    # Lexicographic np.nonzero order. Limit future matches before enumerating triples.
    pairs = list(zip(*np.nonzero(mask)))
    for idx, (i, j) in enumerate(pairs):
        later = [(k, l) for k, l in pairs[idx+1:] if k > i and l > j and
                 pts_a[k] - pts_a[i] <= 1.5 and pts_b[l] - pts_b[j] <= 1.5]
        for (k, l), (m, n) in combinations(later, 2):
            if m > k and n > l:
                offsets = delta[i, j], delta[k, l], delta[m, n]
                if max(offsets) - min(offsets) <= .5:
                    return legacy, True
    return legacy, False


def control_audit(records, saved, current, vectors):
    import numpy as np
    by_id = {x['sample_id']: i for i, x in enumerate(current)}
    results = {}
    for group in ('known_positive_controls', 'negative_control_pairs'):
        counts = Counter()
        cases = []
        for r in saved[group]:
            if 'samples' in r:
                a, b = r['samples']
                left, right = records['B4/' + a], records['B4/' + b]
            else:
                left, right = records['N3/' + r['n3_sample']], records['B4/' + r['current_sample']]
            ta, ha = left
            tb, hb = right
            hits = np.bitwise_count(ha[:, None] ^ hb[None, :]) <= 8
            mask = hits.any(axis=2)
            n, strict = chain_tests(ta, tb, mask)
            assert n == r['multitime_matches']
            row = dict(legacy=n >= 3, ordered=strict,
                       ordered_no_crop_dhash=chain_tests(ta, tb, hits[:, :, :3].any(axis=2))[1],
                       ordered_full_frame_only=chain_tests(ta, tb, hits[:, :, :2].any(axis=2))[1],
                       ordered_full_phash_only=chain_tests(ta, tb, hits[:, :, 0])[1])
            if 'samples' in r:
                lead = mask[:4, :4]
                sim = float(vectors[by_id[a]] @ vectors[by_id[b]])
                hit = max(int(np.trace(lead, offset=k)) for k in (-1, 0, 1))
                row['b7_first4_hash_or_cosine'] = hit >= 3 or sim >= .985
                cases.append(dict(number=r['candidate_number'], first4_hits=hit,
                                  cosine=sim, **row))
            counts.update({k: int(v) for k, v in row.items()})
        results[group] = dict(pairs=len(saved[group]), detected=dict(counts))
        if cases:
            results[group].update(cases=cases, inherited_b1_first_window_hits=sum(
                int(x['detected']) for x in saved['first_window_positive_controls']))
    return results


def queue_audit(records, queue):
    """Replay only the recorded, interrupted prefix. No estimated leak rate."""
    import numpy as np
    counts = Counter()
    for r in queue:
        ta, ha = records['N3/' + r['n3_sample']]
        tb, hb = records['B4/' + r['current_sample']]
        hits = np.bitwise_count(ha[:, None] ^ hb[None, :]) <= 8
        n, strict = chain_tests(ta, tb, hits.any(axis=2))
        assert n == r['multitime_matches']
        counts['original'] += int(n >= 3)
        counts['ordered'] += int(strict)
        counts['cosine_ge_0_985'] += int(r['xclip_cosine'] >= .985)
        for name, columns in [('no_crop_dhash', [0, 1, 2]), ('full_frame', [0, 1]),
                              ('phash_both_crops', [0, 2])]:
            counts['ordered_' + name] += int(strict and chain_tests(
                ta, tb, hits[:, :, columns].any(axis=2))[1])
    return dict(counts)


def count_candidates(a, b, va, vb, available):
    """Exact union totals with and without the current-side fifth sample."""
    import numpy as np
    totals = Counter()
    for start in range(0, len(a), 128):
        left = a[start:start + 128]
        sim = va[start:start + 128] @ vb.T
        nearest = np.argpartition(sim, -50, axis=1)[:, -50:]
        top = np.zeros_like(sim, dtype=bool)
        np.put_along_axis(top, nearest, True, axis=1)
        emb = top & (sim >= .8)
        totals['top50'] += int(top.sum())
        totals['embedding_at_0_8'] += int(emb.sum())
        totals['queries_with_no_eligible_embedding'] += int((~emb.any(axis=1)).sum())
        old = np.zeros_like(emb)
        new = np.zeros_like(emb)
        no_crop_dhash = np.zeros_like(emb)
        full_only = np.zeros_like(emb)
        for shift in (0, 1, -1):
            x, y = max(0, shift), max(0, -shift)
            counts = np.zeros((*sim.shape, 3), dtype=np.uint8)
            for k in range(4 - x):
                hits = np.bitwise_count(left[:, None, x + k, :] ^ b[None, :, y + k, :]) <= 8
                full = hits[:, :, 0] | hits[:, :, 1]
                three = full | hits[:, :, 2]
                counts[:, :, 0] += three | hits[:, :, 3]
                counts[:, :, 1] += three
                counts[:, :, 2] += full
                if k + y == 3:
                    new |= counts[:, :, 0] >= 3
                    no_crop_dhash |= counts[:, :, 1] >= 3
                    full_only |= counts[:, :, 2] >= 3
            old |= counts[:, :, 0] >= 3
            if shift == 1:
                new |= counts[:, :, 0] >= 3
                no_crop_dhash |= counts[:, :, 1] >= 3
                full_only |= counts[:, :, 2] >= 3
        for mask in (old, new, no_crop_dhash, full_only):
            mask &= available[None, :]
        assert not (new & ~old).any()
        for label, mask in [('attempt2_hash', old), ('replay_hash', new),
                            ('replay_hash_without_crop_dhash', no_crop_dhash), ('replay_hash_full_frame', full_only),
                            ('attempt2_union', old | emb), ('replay_union', new | emb),
                            ('replay_union_unfiltered_top50', new | top)]:
            totals[label] += int(mask.sum())
    totals['additional_union_from_fifth_sample'] = totals['attempt2_union'] - totals['replay_union']
    return dict(totals)


def screening():
    import numpy as np
    import torch
    records = {r['key']: (np.asarray(r['pts']), np.asarray(r['hashes'], dtype=np.uint64))
               for r in lines(SCREEN / 'multitime-signatures.jsonl') if not r.get('error')}
    saved = read(REPLAY / 'screen-controls.json')
    partial = read(SCREEN / 'screen-candidates.partial.json')
    queue = partial['positive_candidates']
    by_split = Counter(r['current_split'] for r in queue)
    assert by_split == saved['partial_unreviewed_by_split']
    assert len(set((r['n3_sample'], r['current_sample']) for r in queue)) == len(queue)
    def inputs(path, name):
        data = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        indices = [i for i, r in enumerate(data['rows']) if
                   (r['split'] == 'train' and r['condition'] == 'original' if name == 'N3' else
                    r['split'] in ('train', 'calibration', 'development_test'))]
        rows = [data['rows'][i] for i in indices]
        vectors = data['video'][indices].numpy().astype(np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        packed = np.zeros((len(rows), 5, 4), dtype=np.uint64)
        available = np.zeros(len(rows), dtype=bool)
        for i, r in enumerate(rows):
            item = records.get(name + '/' + r['sample_id'])
            if item is not None:
                assert len(item[0]) >= 5 and (np.diff(item[0]) > 0).all()
                packed[i] = item[1][:5]
                available[i] = True
        return rows, vectors, packed, available
    old, va, a, ok = inputs(N3 / 'features.pt', 'N3')
    current, vb, b, available = inputs(CACHE / 'dense.pt', 'B4')
    assert ok.all() and len(records) == len(old) + available.sum() == saved['decoded_unique_videos']
    keys = ['sample_id', 'ancestor_id', 'source_video_id', 'expected_sha256',
            'original_sha256', 'source_sha256', 'dataset_member']
    for key in keys:
        assert {r[key] for r in old if r.get(key)}.isdisjoint({r[key] for r in current if r.get(key)})
    controls = control_audit(records, saved, current, vb)
    totals = count_candidates(a, b, va, vb, available)
    assert totals['attempt2_union'] == partial['candidate_pairs_from_embedding_top50_or_direct'], totals
    assert totals['replay_union'] == saved['candidate_pairs'], totals
    assert totals['replay_hash'] == saved['first_window_hits'] and totals['embedding_at_0_8'] == saved['embedding_candidates']
    zeros = {}
    for pool, hashes in [('N3', a), ('B4', b[available])]:
        h = hashes[:, :4]
        zeros[pool] = dict(frames=h.shape[0] * 4, first4_zero_full_dhash=int((h[:, :, 1] == 0).sum()),
                           first4_zero_crop_dhash=int((h[:, :, 3] == 0).sum()),
                           crop_dhash_with_at_most_4_set_bits=int((np.bitwise_count(h[:, :, 3]) <= 4).sum()))
    return dict(n3=len(old), current=len(current), signatures=len(records), direct_overlap=0,
                partial_queue=dict(pairs=len(queue), by_split=dict(by_split),
                                   diagnostics=queue_audit(records, queue),
                                   n3_unique=len({r['n3_sample'] for r in queue}),
                                   current_unique=len({r['current_sample'] for r in queue})),
                controls=controls, search=totals, hash_diagnostics=zeros)


# From A-R3 source inventory, snn/mechanism-a@417dac29d6.
CATALOGS = {
    'data/comgenvid_20/manifest.jsonl':
        '66b270757c988123a4388d4615e0e8c307f2c4cf236ef17d41a22e02738a61a0',
    'data/dev_test/aigvdbench/RECEIPT.json':
        'c2c018b71d8a41c0a968674f10e40b88b3e66b6c1e53eaadc46459a4bc9f3fed',
    'data/video_evidence_v1/operational_20261008/catalog.jsonl':
        '520a67417817434fb92694e8ea9a928c917f8feac62808b9242f5e6eb4507321',
    'data/video_evidence_v1/operational_20261008/receipt.json':
        'c1bd1e041e2b5392adb7a1facfd1227778429011837228c680a38801130d6b97',
    'data/video_evidence_expansion_20261008/range_subset_v1/operational/catalog.jsonl':
        'cf324c47bb82013658a990204f8a34d9a973c04ad867d944e96766b6dae85273',
    'data/video_evidence_expansion_20261008/range_subset_v1/operational/receipt.json':
        'ea12aca12e602a38d4240d877155cac9ef33d7cd285674119439e1ff6029b26d',
    'data/video_evidence_expansion_20261008/range_subset_v1/operational/upstream_origin_audit.json':
        '6fe15960d30708b03bf864e22b6c2ad65e3c4508c68cbc79d00dceb0e9dcfb19',
    'data/genvideo_n3_20261201/development_v2/manifest.jsonl':
        '53d139f6d14abdd3e6b81eb6adfce3bbed6f5b7557948f5c3f86e7be5240d99d',
    'data/genvideo_n3_20261201/development_v2/manifest_matched_3fps.jsonl':
        '82a2c908d63130209ff2699514c985f5169c712145f956af32e79630197e192b',
    'data/genvideo_n3_20261201/development_v2/receipt.json':
        '97306caf2e83953ae5d6873efced5b3b6239513f592ca30fbeff932da995441c',
    'data/genvideo_n3_20261201/development_full/manifest_matched_3fps_9780_per_label.jsonl':
        '632fd85da74ba1c36cdb85992481bb776d626d654c355c7311561f12864b2767',
    'data/genvideo_n3_20261201/development_full/receipt.json':
        '7b350c9331649645b5aadcb3cf407d89a9ae2fa04a184ea5e246d56b60ad6bb6',
}


def main():
    import os
    for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[variable] = '2'
    if not __debug__:
        raise RuntimeError('Python assertions required')
    for path, digest in CATALOGS.items():
        assert sha(ROOT / path) == digest, path
    result = dict(a_inventory_hashes_verified=len(CATALOGS),
                  cloud_run=str(B7.relative_to(ROOT)), receipts=verify_receipts(),
                  inputs=rgb_and_pixels(), screening=screening(),
                  interpretation='Post-hoc diagnostics only. No eligibility or detector performance inferred.')
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
