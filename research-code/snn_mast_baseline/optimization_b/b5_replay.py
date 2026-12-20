"""Replay one frozen D endpoint with four paired seven-channel inputs."""

from pathlib import Path
import sys
from time import perf_counter

from b3_data import atomic, report
from b3_train import new_model, old_config
from b4_protocol import context as b4_context
from b5_data import VIEWS, cells, context, cell_name, headroom, load_scores
from p08_learning import score
from readout import CACHE, read_json, require, sha
import numpy as np
import torch


def replay(root, cfg, key, cell):
    started = perf_counter()
    seed, direction, arm, _ = cell
    require(cell in set(cells(cfg, ('D',))), 'Unregistered frozen replay')
    require(torch.__version__ == '2.8.0+cu128', 'Frozen runtime version')
    prior = Path(cfg['input_run'])
    old_cfg, old_key = b4_context(prior)
    model_dir = prior / 'models' / cell_name(cell)
    reference = read_json(model_dir / 'complete.json')
    input_file = root / 'inputs.json'
    inputs = read_json(input_file)
    require(all(inputs[name] == digest for name, digest in key.items()) and
            inputs['prior_hashes'] == cfg['prior_hashes'], 'Input receipt identity')
    cal, dev = [np.asarray(inputs[name], dtype=np.int64) for name in ('cal', 'dev')]
    archive = load_scores(model_dir / 'scores.npz', dev, cal)
    require(sha(model_dir / 'latest.pt') == reference['checkpoint_sha256'] and
            sha(model_dir / 'scores.npz') == reference['scores_sha256'], 'Frozen model digest')
    folder = root / 'models' / cell_name(cell)
    folder.mkdir(exist_ok=True)
    require(not (folder / 'complete.json').exists(), 'Replay is already published')
    old = torch.load(CACHE, weights_only=True, map_location='cpu', mmap=True)
    short = torch.load(prior / 'short.pt', weights_only=True, map_location='cpu', mmap=True)
    allowed = np.r_[cal, dev]
    require(bool(short['covered'][allowed].all()), 'Selected replay rows uncovered')
    original, resized = (pack['residual'][allowed] for pack in (old, short))
    require(original.dtype == resized.dtype == torch.float32 and original.shape == resized.shape
            and list(original.shape[1:]) == cfg['residual_shape'][1:], 'Paired residual shape')
    recipe = old_config(prior, old_cfg)
    model = new_model(old_cfg, recipe, old, seed, arm)
    state = torch.load(model_dir / 'latest.pt', map_location='cpu', weights_only=True)
    identity = dict(**old_key, seed=seed, direction=direction, arm=arm, regime='D',
                    **{k: reference[k] for k in ('order', 'view_order', 'lr', 'short_sha256', 'backend')})
    require(state['identity'] == identity and state['step'] == 612 and state['visits'] == 38560,
            'Frozen checkpoint state identity')
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    del state
    io_elapsed = perf_counter() - started
    cal_ix = torch.arange(len(cal))
    dev_ix = torch.arange(len(cal), len(allowed))
    output = dict(cal_indices=cal, dev_indices=dev)
    verified = {}
    for tag in VIEWS:
        pixels = resized[:, :, :5] if tag[0] == '1' else original[:, :, :5]
        trajectory = resized[:, :, 5:] if tag[1] == '1' else original[:, :, 5:]
        joined = torch.cat((pixels, trajectory), dim=2)
        require(torch.equal(joined[:, :, :5], pixels) and torch.equal(joined[:, :, 5:], trajectory),
                f'Channel splice {tag}')
        if tag in ('00', '11'):
            baseline = original if tag == '00' else resized
            require(torch.equal(joined, baseline), f'Channel endpoint reconstruction {tag}')
        else:
            complement = resized if tag == '10' else original
            reset = torch.cat((joined[:, :, :5], complement[:, :, 5:]), dim=2)
            require(torch.equal(reset, complement), f'Reversible channel splice {tag}')
        for label, ix in [('cal', cal_ix), ('dev', dev_ix)]:
            value = score(arm, model, joined, ix)[0].numpy()
            output[f'{tag}_{label}'] = value
        if tag in ('00', '11'):
            names = ('calibration', 'original') if tag == '00' else ('short_calibration', 'short320')
            peak, changes = 0., 0
            for name, label in zip(names, ('cal', 'dev'), strict=True):
                value = output[f'{tag}_{label}']
                peak = max(peak, float(np.max(np.abs(value - archive[name]))))
                changes += sum(int(np.count_nonzero((value > cut) != (archive[name] > cut)))
                               for cut in reference['cutoffs'])
            require(peak <= cfg['replay_logit_max_abs_diff'] and changes == cfg['threshold_flips_allowed'],
                    f'Original/short frozen replay {tag}: {peak}, {changes}')
            verified[tag] = dict(max_abs_delta=peak, flips=changes)
    # Use the archived original calibration values to preserve the exact threshold.
    output['calibration'] = archive['calibration']
    scores = folder / 'scores.npz'
    atomic(scores, lambda stream: np.savez_compressed(stream, **output))
    report(folder / 'complete.json', dict(**key, name=cell_name(cell), input_sha256=sha(input_file),
           frozen_checkpoint_sha256=reference['checkpoint_sha256'], frozen_scores_sha256=reference['scores_sha256'],
           scores_sha256=sha(scores), dev=len(dev), calibration=len(cal), cutoffs=reference['cutoffs'],
           channel_checks=list(VIEWS), endpoints=verified, source_io_seconds=io_elapsed,
           service_seconds=perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated(),
           free_bytes=headroom(root, cfg)))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    path = Path(sys.argv[1])
    cfg, identity = context(path)
    replay(path, cfg, identity, (int(sys.argv[2]), *sys.argv[3:]))
