"""Cloud CPU only. Read existing scores and references without modifying any run."""
import json
from pathlib import Path
import numpy as np
from baseline import HERE, CLOUD, sha

root = Path('/root/autodl-tmp/cvpr27')
p = root / CLOUD['input_run']
ref = json.loads((HERE/'B4_D_REFERENCE.json').read_text())
assert sha(root/CLOUD['b4_archive']) == ref['B4_receipt']
assert sha(root/CLOUD['helper']) == CLOUD['helper_sha256']
assert sha(p/'views.json') == json.loads((root/CLOUD['b4_archive']).read_text())['cloud_sha256']['views.json']
entries = json.loads((p/'views.json').read_text())['rows']
roles = {e['row']: e['role'] for e in entries}
assert len(entries) == len(roles) == 4576
panels = {}
for panel, v in CLOUD['source_index'].items():
    path = root/CLOUD['panel_path']/v['file']
    assert sha(path) == v['sha256']
    panels[panel] = np.load(path, allow_pickle=False)
    assert len(set(panels[panel].tolist())) == 3*int(panel)
assert set(panels['989']) <= set(panels['993'])
checked = 0
for name, item in ref['endpoints'].items():
    m = p/'models'/name
    for f, k in [('complete.json','receipt_sha256'), ('latest.pt','checkpoint_sha256'), ('scores.npz','scores_sha256')]:
        assert sha(m/f) == item[k], name
    with np.load(m/'scores.npz', allow_pickle=False) as data:
        threshold = np.sort(data['calibration'])[-21]
        assert len(data['calibration']) == 400
        assert all(roles[i] == 'real' for i in data['cal_indices'])
        predictions = dict(zip(data['dev_indices'], data['original'] > threshold, strict=True))
        assert predictions.keys() == set(panels['993'])
        for panel, indices in panels.items():
            names = ['real','HunyuanVideo','Wan2.1']
            if name.split('-')[1] == 'W':
                names[1:] = names[1:][::-1]
            for metric, role in zip(['fpr','seen','held'], names):
                y = [predictions[i] for i in indices if roles[i] == role]
                assert len(y) == int(panel), (role, set(roles.values()))
                assert abs(np.mean(y) - ref['panels'][panel]['cells'][name][metric]) < 1e-12
                checked += 1
assert checked == 72
print(json.dumps(dict(endpoints=len(ref['endpoints']), endpoint_files=36, fixed_rate_matches=checked,
                      reference_sha256=sha(HERE/'B4_D_REFERENCE.json'), status='pass')))
