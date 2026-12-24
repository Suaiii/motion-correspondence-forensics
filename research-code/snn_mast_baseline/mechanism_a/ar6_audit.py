"""Stage 0A. Authenticate both archives and count transport support on CPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ar5_evidence as previous
import ar5_tables
from ar6_core import (A, B4, CELLS, CFG, CODE, DIRECTIONS, JOINT, OLD, R5, RECORD, REFERENCE,
                      ROLES, RUN, SEEDS, SHARED, SPLITS, TIERS, archive, check, check_run, cuts,
                      digest, free, indices, label, negative, panel, positions, read, report, save,
                      sealed, sha, table, tier, view_index)


def roster(rows, seed, direction):
    """Recreate D's actual row order from the two role streams. No optimizer."""
    def rng(*keys):
        data = '|'.join(map(str, ('b4-cross-render-v1', seed, *keys)))
        return torch.Generator().manual_seed(int.from_bytes(bytes.fromhex(digest(data.encode()))[:8], 'little'))

    streams, ancestors = [], []
    for role in ('real', ROLES[1 + DIRECTIONS.index(direction)]):
        pool = sorted((i for i, row in enumerate(rows) if row['split'] == 'train' and
                       row['archive_role'] == role), key=lambda i: rows[i]['ancestor_id'])
        check(len(pool) == 399, 'training pool')
        ancestors.append([rows[i]['ancestor_id'] for i in pool])
        gen = rng(role, 'order')
        permutation = torch.cat([torch.randperm(399, generator=gen) for _ in range(49)])
        streams.append(iter(torch.tensor(pool)[permutation[:19280]].tolist()))
    check(ancestors[0] == ancestors[1] and len(set(ancestors[0])) == 399, 'training ancestors')
    slots = rng('slots')
    result = []
    for step in range(1, 613):
        k = 22 + ((step // 19 - 1) % 2)
        sizes = (k, 45 - k) if step % 19 == 0 else (32, 32)
        ids = [next(s) for s, count in zip(streams, sizes, strict=True) for _ in range(count)]
        result.extend(torch.tensor(ids)[torch.randperm(len(ids), generator=slots)].tolist())
    real = [i for i in result if rows[i]['archive_role'] == 'real']
    check(len(set(result)) == 798 and len(real) == 19280 and len(result) == 38560, 'visit counts')
    return digest(np.asarray(result, '<i8').tobytes()), real


def model_check(splits):
    dense = torch.load(SHARED['dense'], map_location='cpu', weights_only=True, mmap=True)
    for ids in splits.values():
        for chunk in np.array_split(ids, 20):
            check(torch.isfinite(dense['residual'][chunk]).all(), 'nonfinite input')
    train, seals = {}, {}
    for seed in SEEDS:
        for direction in DIRECTIONS:
            order, real = roster(dense['rows'], seed, direction)
            check(set(real) == {i for i in splits['train'] if dense['rows'][i]['archive_role'] == 'real'},
                  'common real training rows')
            train[f'{seed}-{direction}'] = dict(order=order, real_visits_sha256=digest(np.asarray(real,'<i8').tobytes()),
                                              unique_real=len(set(real)), unique_fake=399)
        check(train[f'{seed}-H']['real_visits_sha256'] == train[f'{seed}-W']['real_visits_sha256'], 'real order')
    for cell in CELLS:
        s, d, arm = cell
        tag = label(cell) + '-D'
        record = REFERENCE['endpoints'][tag]
        check(record['order'] == train[f'{s}-{d}']['order'], 'D schedule')
        folder = B4 / 'models' / tag
        complete = sealed(folder / 'complete.json', record['receipt_sha256'])
        sha(folder / 'latest.pt', record['checkpoint_sha256'])
        state = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True, mmap=True)
        expected = dict(seed=s, direction=d, arm=arm, regime='D', order=record['order'], lr=record['lr'],
                        config_sha256=SHARED['b4_config_sha256'], view_order='original-only')
        check(all(state['identity'][k] == complete[k] == v for k, v in expected.items()) and
              state['step'] == complete['steps'] == 612 and state['visits'] == complete['visits'] == 38560 and
              state['short_visits'] == 0 and state['initial'] == record['initial_sha256'] == complete['initial_sha256']
              and state['next_batch'] is None and complete['cutoffs'] == cuts(archive(cell, 'D', splits)[0]), tag)
        for method in ('D', 'aligned'):
            name = label(cell) + '-' + method
            if method == 'aligned':
                folder = OLD / 'models' / name
                record = R5['trained'][name]
                sha(folder / 'baseline-replay.json', record['baseline_replay_sha256'])
                state = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True, mmap=True)
            check(all(torch.isfinite(t).all() for t in state['model'].values()), 'nonfinite model')
            seals[name] = {k: record[k] for k in ('receipt_sha256', 'checkpoint_sha256', 'scores_sha256')}
    return train, seals


def coverage(a, b, valid):
    """Per-row target and source repetition. Columns t2..7 plus union over steps."""
    check(a.shape == b.shape == valid.shape and a.shape[1:] == (6, 196), 'field dimensions')
    moved = a != np.arange(196)
    check(np.array_equal(moved, b != np.arange(196)) and (valid | ~moved).all(), 'fallback')
    changed = a != b
    seen = moved.cumsum(axis=1)
    counts = dict(valid=valid.sum(2), fixed_same=np.full(a.shape[:2],196),
                  aligned_same=(~moved).sum(2), moved=moved.sum(2), sham_changed=changed.sum(2),
                  first_p=(moved & (seen == 1)).sum(2), repeated_p=(moved & (seen > 1)).sum(2))
    total = {name: x.sum(1) for name, x in counts.items()}
    total['p_repeated_cells'] = (seen[:, -1] > 1).sum(1)
    total['clips_with_repeat'] = (total['repeated_p'] > 0).astype(int)
    for name, matrix in [('aligned', a), ('sham', b)]:
        distinct, pairs, repeated = [], [], []
        for mask, f in zip(moved, matrix, strict=True):
            t, p = np.nonzero(mask)
            q = f[t, p]
            distinct.append(len(set(q)))
            pairs.append(len(set(zip(p, q))))
            repeated.append(len(set(zip(t, q))) - len(set(q)))
        total[name + '_unique_q'] = np.array(distinct)
        total[name + '_q_repeat_steps'] = np.array(repeated)
        total[name + '_unique_pair'] = np.array(pairs)
    check(np.array_equal(total['first_p'] + total['repeated_p'], total['moved']), 'repeat arithmetic')
    return counts, total


def coverage_export(views, splits):
    rows_out, steps_out, compact = [], [], {}
    for phase, ids in [('train', splits['train']), ('evaluation', np.r_[splits['calibration'], splits['development_test']])]:
        rows, aligned, sham, valid = positions(phase, ids)
        rec = sealed(OLD / phase / 'per-row.json', R5['fields'][phase]['stats_sha256'])
        indices([v['row'] for v in rec], rows, 'per-row')
        counts, total = coverage(aligned, sham, valid)
        for col, field in [('moved', 'moved'), ('valid','reliable'), ('sham_changed','sham_changed')]:
            check(np.array_equal(total[col], [v[field] for v in rec]), 'per-row ' + col)
        save(RUN / f'{phase}-support.npz', rows=rows, **total)
        compact[phase] = sha(RUN / f'{phase}-support.npz')
        index = {i: j for j, i in enumerate(rows)}
        groups = {'train': ids} if phase == 'train' else {'calibration': splits['calibration'],
                  '989': panel(989, views).ravel(), '993': panel(993, views).ravel()}
        for group, selected in groups.items():
            for direction in DIRECTIONS:
                roles = ROLES if direction == 'H' else (ROLES[0], ROLES[2], ROLES[1])
                for role, kind in zip(roles, ('real','seen','held'), strict=True):
                    if group == 'train' and kind == 'held' or group == 'calibration' and kind != 'real':
                        continue
                    ix = np.array([index[i] for i in selected if views[i]['role'] == role])
                    base = dict(split=group, source=direction, role=role, kind=kind)
                    for t in range(6):
                        steps_out.append(dict(**base, t=t+2, clips=len(ix), positions=len(ix)*196,
                                             **{k: v[ix,t].sum() for k, v in counts.items()}))
                    bins = tier(total['moved'][ix])
                    for l, name in enumerate((*TIERS, 'all')):
                        use = ix[bins == l] if l < 3 else ix
                        rows_out.append(dict(**base, tier=name, clips=len(use), positions=len(use)*1176,
                                             **{k: v[use].sum() for k, v in total.items()}))
    return compact, {k: table(RUN / 'export' / f'{k}.csv', v) for k,v in
                     [('support',rows_out), ('support_steps',steps_out)]}


def main():
    start = perf_counter()
    meta = check_run()
    torch.set_num_threads(1)
    check(str(OLD) == R5['run'] and R5['provenance']['commit'] == CFG['ar5_training_sha'], 'A-R5 origin')
    sha(OLD / 'closeout-69a90165264c/receipt.json', A['receipt_sha256'])
    old, ref, b4, shared = previous.provenance(OLD)
    check(old == R5['provenance'] and shared == SHARED and ref == REFERENCE and b4 == B4, 'archive provenance')
    cloud_check = CODE / JOINT / 'ar5-b9/check_cloud.py'
    replay = json.loads(subprocess.check_output([sys.executable, '-B', cloud_check], text=True))
    check(replay == read(cloud_check.with_name('CLOUD_CHECK.json')), 'B4 fixed operating points')
    views, ids, panels, overlaps = previous.inventory(old, b4, shared)
    joined, splits = view_index()
    check(views == joined, 'view identity')
    for part in SPLITS:
        indices(splits[part], ids[part], part)
    for n in (989, 993):
        indices(np.sort(panel(n, views).ravel()), panels[n], 'panel')
    _, fields = previous.verify_fields(OLD, old, views, ids)
    check(fields == R5['fields'], 'A-R5 sealed transport fields')
    history = sealed(OLD / 'aligned-analysis.json', ar5_tables.ANALYSIS_SHA)
    _, trained, _ = previous.endpoints(OLD, b4, shared, ref, old, fields, ids, history)
    check(trained == R5['trained'] and len(trained) == 12, 'A-R5 endpoint receipts')
    train, models = model_check(splits)
    support, exports = coverage_export(views, splits)
    result = dict(commit=RUN.name, config=meta['config_sha256'], old_receipt=A['receipt_sha256'],
                  previous_snapshot=old['commit'], b4=replay, dependency_files=144, splits={k:len(v) for k,v in ids.items()},
                  cross_split_overlap=overlaps, training=train, negative_rejected=negative(splits['calibration']),
                  models=models, inputs={k: old[k] for k in ('cache_sha256','views_sha256','indices',
                  'training_config_sha256','b4_receipt_sha256','qualification_sha256','dependencies_sha256')},
                  fields={k: fields[k] for k in ('train','evaluation')}, support=support, exports=exports,
                  free_bytes=free(), seconds=perf_counter()-start, status='pass')
    report(RUN / 'inputs.json', result)
    print('CPU archive and fields verified', replay, 'models', len(models), flush=True)


if __name__ == '__main__':
    main()
