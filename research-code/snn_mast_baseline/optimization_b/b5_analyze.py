"""Evaluate the B5 transfer comparisons and paired channel intervention."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

from b3_data import report
from b5_data import VIEWS, cell_name, cells, context, load_scores
from b5_stats import ARMS, TARGETS, DrawBlock, add, cpu_panel, cuts, hit_block, matched_margins, panel_positions, summaries, weights
from readout import read_json, require, sha
import numpy as np
import torch


def collect(root, cfg, key, source, use_replay):
    dev, cal = (np.asarray(source[name]) for name in ('dev', 'cal'))
    prior = Path(cfg['input_run'])
    arrays = {}
    for cell in cells(cfg, ('D',) if use_replay else ('D', 'M')):
        name = cell_name(cell)
        if use_replay:
            folder = root / 'models' / name
            receipt = read_json(folder / 'complete.json')
            require(receipt['name'] == name and all(receipt[k] == v for k,v in key.items())
                    and receipt['input_sha256'] == sha(root / 'inputs.json')
                    and sha(folder / 'scores.npz') == receipt['scores_sha256'], f'Replay receipt: {name}')
            with np.load(folder / 'scores.npz', allow_pickle=False) as f:
                require(np.array_equal(f['dev_indices'], dev) and np.array_equal(f['cal_indices'], cal),
                        f'Replay row axis: {name}')
                require(all(f[f'{v}_{split}'].shape == ids.shape and f[f'{v}_{split}'].dtype == np.float32
                            and np.isfinite(f[f'{v}_{split}']).all()
                            for v in VIEWS for split, ids in [('dev', dev), ('cal', cal)]), 'Replay score shape')
                arrays[cell] = {**{v: f[f'{v}_dev'] for v in VIEWS}, 'calibration': f['calibration']}
        else:
            arrays[cell] = load_scores(prior / 'models' / name / 'scores.npz', dev, cal)
    return arrays


def arrange(cfg, panel, source, arrays, regime, view):
    pos = panel_positions(source, panel)
    ordered = [[[arrays[seed, direction, arm, regime] for seed in cfg['seeds']]
                for direction in TARGETS] for arm in ARMS]
    score = np.asarray([[[row[view][pos] for row in seq] for seq in arm] for arm in ordered])
    real = np.asarray([[[row['calibration'] for row in seq] for seq in arm] for arm in ordered])
    return score, real


def compare_b4(cfg, source, arrays, archived, control):
    maximum = 0.
    checked = 0
    evidence = {}
    for panel in ('989', '993'):
        table = archived['results'][panel]['contrasts']
        recall = {}
        for regime, view in product(('D', 'M'), ('original', 'short320')):
            logits, cal = arrange(cfg, panel, source, arrays, regime, view)
            for alpha, rank in cfg['strict_greater_ranks'].items():
                hit = (logits > np.sort(cal, axis=-1)[..., -rank, None, None]).mean(axis=-1)
                for t, a in product(range(2), repeat=2):
                    label, role = TARGETS[t], ('hunyuan', 'wan')[t]
                    realized = hit[a,t,:,t+1] - hit[a,1-t,:,t+1]
                    expected = table[f'migration_loss|{label}|{ARMS[a]}|{regime}|{view}'][f'{alpha}|fixed|{role}']['per_seed']
                    maximum = max(maximum, float(np.max(np.abs(realized-expected))))
                    checked += len(realized)
                recall[regime,view,alpha] = (hit[:,0,:,2]+hit[:,1,:,1])/2
        for view, alpha, a in product(('original', 'short320'), cfg['strict_greater_ranks'], range(2)):
            direct, mixed = (recall[r,view,alpha][a] for r in ('D', 'M'))
            actual = mixed-direct
            expected = table[f'M_minus_D|cross|{ARMS[a]}|{view}'][f'{alpha}|fixed']['per_seed']
            maximum = max(maximum, float(np.max(np.abs(actual-expected))))
            checked += len(actual)
        mean = float((recall['M','original','0.05'][0]-recall['D','original','0.05'][0]).mean())
        require(abs(mean-control['panels'][panel]['main']['point']) <= 1e-12, 'B4 total-control gain')
        evidence[panel] = mean
    require(maximum <= 1e-12, f'B4 predictions do not reproduce the archived target loss: {maximum}')
    return dict(max_abs_error=maximum, checked=checked, main_gain=evidence)


def path_differences(raw, family):
    out = {}
    for target in TARGETS:
        pixels_minus_trajectory = []
        for arm in ARMS:
            prefix = f'{target}/{arm}'
            all_rates = {suffix: [raw[f'{v}/{prefix}/{family}/{suffix}'] for v in VIEWS]
                         for suffix in ('seen', 'held', 'net')}
            for suffix, (base, pix, traj, both) in all_rates.items():
                p0, p1 = pix-base, both-traj
                x0, x1 = traj-base, both-pix
                p, x = (p0+p1)/2, (x0+x1)/2
                require(np.allclose(p+x, both-base, atol=1e-12, rtol=0), 'Symmetric channel decomposition')
                add(out, f'{prefix}/{family}/{suffix}', dict(P=p, X=x, I=both-pix-traj+base,
                    P_minus_X=p-x, P_first=p0, P_second=p1, X_first=x0, X_second=x1, total=both-base))
                if suffix == 'net':
                    pixels_minus_trajectory.append((p,x,p-x,both-pix-traj+base))
        add(out, f'{target}/arm_difference/{family}/net',
            {label: a-b for label,a,b in zip(('P','X','P_minus_X','I'), *pixels_minus_trajectory, strict=True)})
    return out


def all_path_rates(hits, logits, block):
    out = {}
    base = hits['00']
    for view in VIEWS:
        current = hits[view]
        for t, a in product(range(2), repeat=2):
            prefix = f'{view}/{TARGETS[t]}/{ARMS[a]}'
            for suffix, direction in (('seen',t), ('held',1-t)):
                scores = current[a,direction,:,:,t+1]
                prior = base[a,direction,:,:,t+1]
                real = current[a,direction,:,:,0]
                prior_real = base[a,direction,:,:,0]
                out[f'{prefix}/fixed/{suffix}'] = block.mean(scores)
                add(out, f'{prefix}/{suffix}', dict(fpr=block.mean(real),
                    added_miss=block.mean(prior & ~scores), corrected_miss=block.mean(~prior & scores),
                    added_fpr=block.mean(~prior_real & real), corrected_fpr=block.mean(prior_real & ~real)))
                for role, j in (('generated',t+1), ('real',0)):
                    delta = logits[view][a,direction,:,j].astype(np.float64) - logits['00'][a,direction,:,j]
                    add(out, f'{prefix}/{suffix}/{role}', dict(logit_shift=block.static_mean(delta),
                        absolute_logit_shift=block.static_mean(np.abs(delta))))
            out[f'{prefix}/fixed/net'] = out[f'{prefix}/fixed/seen'] - out[f'{prefix}/fixed/held']
    out.update(path_differences(out, 'fixed'))
    return out


def path_panel(cfg, source, arrays, panel):
    ordered = {v: arrange(cfg, panel, source, arrays, 'D', v) for v in VIEWS}
    logits = {v: pair[0] for v, pair in ordered.items()}
    cal = ordered['00'][1]
    dev, cal_weight, seed = weights(cfg, panel)
    m = len(cfg['seeds'])
    output = {}
    for alpha, rank in cfg['strict_greater_ranks'].items():
        for re in (False, True):
            threshold = cuts(cal, cal_weight, float(alpha), rank, re)
            metrics = defaultdict(list)
            for start in range(0, len(dev), 64):
                end = start+64
                block = DrawBlock(dev[start:end], seed[start:end])
                hits = {v: hit_block(scores, threshold, start, end) for v, scores in logits.items()}
                for k, value in all_path_rates(hits, logits, block).items():
                    metrics[k].append(value)
            output[f'{alpha}/{"recalibrated" if re else "fixed"}'] = summaries(metrics, m)
    raw = {f'{v}/{k}': val for v, values in logits.items() for k, val in matched_margins(values, dev, seed).items()}
    raw.update(path_differences(raw, 'matched5'))
    output['matched'] = summaries({name: [value] for name,value in raw.items()}, m)
    return output


def main(root, stage):
    started = perf_counter()
    cfg, key = context(root)
    source = read_json(root / 'inputs.json')
    require(all(source[name] == value for name,value in key.items()), 'Input transaction identity')
    arrays = collect(root, cfg, key, source, use_replay=stage=='paths')
    panels, cases = {}, {}
    envelope = dict(**key, input_sha256=sha(root/'inputs.json'), draws=cfg['bootstrap_draws'], panels=panels)
    if stage == 'cpu':
        prior = Path(cfg['input_run'])
        control = read_json(root / 'research/records/2026-12-04-snn-propagation/optimization-b/B4_REPLAY_20261214.json')
        envelope['b4_reproduction'] = compare_b4(cfg, source, arrays, read_json(prior/'result.json'), control)
    for panel in ('989', '993'):
        print(stage, panel, flush=True)
        if stage == 'cpu':
            panels[panel] = {}
            for regime, view in product(('D','M'), ('original','short320')):
                logits, cal = arrange(cfg, panel, source, arrays, regime, view)
                cpu_panel(cfg, source, panel, logits, cal, f'{regime}/{view}', panels[panel], cases)
        else:
            panels[panel] = path_panel(cfg, source, arrays, panel)
    if stage == 'cpu':
        report(root / 'cases.json', cases)
        envelope['case_sha256'] = sha(root/'cases.json')
        envelope['cases_opaque'] = {t: {k: [{f: row[f] for f in ('case','frequency','seeds','median_signed_margin',
                                      'minimum_absolute_margin')} for row in group] for k,group in rows.items()}
                                    for t,rows in cases.items()}
        envelope['strata_cuts'] = source['cuts']
    else:
        envelope['input_doses'] = source['doses']
    envelope['cpu_seconds'] = perf_counter()-started
    report(root / f'{stage}.json', envelope)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(Path(sys.argv[1]), sys.argv[2])
