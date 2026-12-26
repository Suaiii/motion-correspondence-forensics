"""Exercise the dense endpoint, checkpoint recovery and paired masks on synthetic data only."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import queue_control as control
from common import CFG, check, digest, read, sha
from engine import configure, load_checkpoint, make_identity, model_hash, plan, predict, train
from reference import Dense, torch
from test_event import CPU, SMALL, Cache, VIEWS, build, fixture, np, rows
import test_event


def many_controls():
    base = rows()
    extra = [dict(base[10], sample_id=f'real_{i}', ancestor_id=f'id_{i}',
                  expected_sha256=digest(f'control{i}'.encode())) for i in range(49)]
    return base + extra


def simulate(root):
    configure()
    with patch.dict(CFG, dict(SMALL, calibration_real=51)), patch.object(test_event, 'rows', many_controls):
        caches = {}
        for view in VIEWS:
            fixture(root, view)
            caches[view] = Cache(view, root, clean=caches.get('clean'))
        data = caches['clean']
        groups, order = plan(data, 17)
        code = dict(commit='d'*40, config_sha256='c'*64)
        for arm in ['AN', 'SD', 'TC', 'TF']:
            def model():
                return Dense(17) if arm == 'AN' else build(17, arm)
            identity = make_identity(code, 17, arm, data, model(), order)
            folder, dest = root/arm, root/'masks'/arm
            folder.mkdir()
            dest.mkdir(parents=True)
            with redirect_stdout(StringIO()):
                train(folder, data, groups, model(), identity, CPU, stop_after=2)
                end = train(folder, data, groups, model(), identity, CPU)
            net = model()
            load_checkpoint(folder, identity, net, CPU)
            check(model_hash(net) == end['state_sha256'], 'checkpoint readback')
            for view, cache in caches.items():
                meta = predict(folder, cache, net, identity, CPU)
                for _ in range(2):
                    control.mask_view(net, CPU, caches, view, folder, dest, meta, code)
                m = read(dest/(view+'.ready.json'))
                check(m['empty_flips'] == m['empty_max_abs'] == 0 and
                      sha(dest/(view+'.npz')) == m['sha256'], 'empty mask or archive')
                with np.load(dest/(view+'.npz'), allow_pickle=False) as z:
                    check(z['sample_id'].tolist() == caches['scale320'].ids and
                          np.any(z['edge'] != z['center']), 'mask pairing')
            check(model_hash(net) == end['state_sha256'], 'weights mutated in masked replay')
            print(arm, 'synthetic resume + four paired double replays passed')


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        simulate(Path(tmp))
