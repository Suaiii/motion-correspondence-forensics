"""Score fixed P0.8 checkpoints on two identity-matched development views."""
import json
import fcntl
from pathlib import Path
import torch
from evaluate import auc
from train_temporal import make_scoring_model, score_batch, statistic_features
from run import digest
from p08_dev import OUT, SHA


def macro(rows, scores):
    real = [x for r, x in zip(rows, scores) if r['label'] == 0]
    values = {g: auc(real, [x for r, x in zip(rows, scores) if r['generator'] == g])
              for g in ('HunyuanVideo', 'Wan2.1')}
    return dict(per_generator=values, macro=sum(values.values()) / 2)


@torch.inference_mode()
def score():
    torch.set_num_threads(2)
    old = Path('runs/r016_cache_fix_20261212_v1/cache/dense.pt')
    if digest(old) != '7f13246d15d971567ed6d40683716881a5668106c1f5d8407a1ceb7dfd574183':
        raise ValueError('wrong v1')
    data = torch.load(old, map_location='cpu', weights_only=True)
    data['statistics'] = statistic_features(data['residual'])
    data['semantic'] = data['video']
    dev = {x['sample_id']: i for i, x in enumerate(data['rows']) if x['split'] == 'development_test'}
    result = {'status': 'development_only', 'shortcut_pass': False, 'train_sha': (OUT/'commit').read_text().strip(),
              'arms': {}}
    for arm in ('statistics', 'semantic', 'i1d1', 'i1d0'):
        prefix = OUT / 'short' / arm
        meta = json.loads(prefix.with_suffix('.json').read_text())
        assert meta['cache_sha256'] == SHA and meta['updates'] == 100 and meta['seed'] == 17
        rows = [x for x in map(json.loads, prefix.with_suffix('.jsonl').read_text().splitlines())
                if x['split'] == 'development_test']
        assert len(rows) == len(dev) == 3000 and set(dev) == {x['sample_id'] for x in rows}
        indices = torch.tensor([dev[r['sample_id']] for r in rows])
        assert all(data['rows'][i][key] == row[key] for row, i in zip(rows, indices.tolist())
                   for key in ('label', 'ancestor_id', 'generator'))
        model = make_scoring_model(arm, data, 2.0).cuda().eval()
        model.load_state_dict(torch.load(prefix.with_suffix('.pt'), weights_only=True, map_location='cpu'))
        alt = torch.cat([score_batch(arm, model, data, b, 'cuda').cpu() for b in indices.split(8)])
        assert torch.isfinite(alt).all()
        main = [r['logit'] for r in rows]
        base = macro(rows, main)
        altered = macro(rows, [r['shuffled_logit'] for r in rows])
        result['arms'][arm] = dict(training_auroc=meta['train_auroc'], training_seconds=meta['training_seconds'],
            v2=base, shuffled=altered, drop=base['macro'] - altered['macro'], v1=macro(rows, alt.tolist()),
            mean_abs_logit_drift=float((alt - torch.tensor(main)).abs().mean()),
            block_nonzero=meta['block_nonzero'], loss=meta['loss_history'])
        print(arm, base['macro'], altered['macro'], flush=True)
    (OUT/'p08_summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    if not (OUT/'short.done').exists():
        raise RuntimeError('missing training receipts')
    with Path('runs/r016_training_20261201/gpu.lock').open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        score()
