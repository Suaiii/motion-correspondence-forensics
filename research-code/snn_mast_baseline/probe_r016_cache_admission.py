"""Probe frozen semantic signal and model-visible format/cadence on held-out ancestors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from audit_r016_cache_alignment import load, role, stats
from audit_native_windows import file_hash


def input_visible_shortcuts(residual):
    # The network sees only tensors; post-normalization geometry and declared cadence
    # are constant. Derive cadence proxies from visible first-order pixel changes,
    # excluding absolute clip motion magnitude and all source metadata/PTS.
    parts = []
    for chunk in residual.split(128):
        first_order = chunk[:, 1:, :4].abs().flatten(3)
        energy = first_order.mean((2, 3))
        relative = energy / energy.mean(1, keepdim=True).clamp_min(1e-8)
        active = (first_order > 1e-6).float().mean((2, 3))
        changes = torch.diff(relative, dim=1).abs()
        proxies = [relative, active, changes, (energy <= 1e-8).float(),
                   relative[:, 1::2].mean(1, keepdim=True) - relative[:, ::2].mean(1, keepdim=True)]
        parts.append(torch.cat(proxies, dim=1))
    return torch.cat(parts).numpy()


def measure(name, model, features, train, heldout, labels, roles):
    model.fit(features[train], labels[train])
    predictions = model.predict_proba(features[heldout])[:, 1]
    fake = labels[heldout].astype(bool)
    eval_roles = roles[heldout]
    groups = sorted(set(eval_roles[fake]))
    per_role = {}
    for group in groups:
        subset = ~fake | (eval_roles == group)
        per_role[group] = float(roc_auc_score(fake[subset], predictions[subset]))
    return dict(name=name, pooled_auroc=float(roc_auc_score(fake, predictions)),
                macro_auroc=float(np.mean(list(per_role.values()))), per_generator=per_role)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    start = perf_counter()
    config = json.loads(args.config.read_text())
    torch.set_num_threads(2)
    data = load(args.cache)
    rows = data['rows']
    cohort = stats(rows, expected_native=True)
    if data['source'].get('ordered_sample_id_sha256') != cohort['ordered_sample_id_sha256']:
        raise ValueError('admission requires an ordered fixed cache')
    split = np.array([row['split'] for row in rows])
    roles = np.array([role(row) for row in rows])
    labels = np.array([row['label'] for row in rows])
    train, heldout = split == 'train', split == 'development_test'
    seed = config['audit_seed']
    linear = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=seed))
    semantic = measure('frozen_xclip_logistic', linear(), data['video'].float().numpy(),
                       train, heldout, labels, roles)
    shortcut_features = input_visible_shortcuts(data['residual'])
    shortcut = [measure('visible_cadence_logistic', linear(), shortcut_features, train, heldout, labels, roles),
                measure('visible_cadence_hist_gradient_boosting', HistGradientBoostingClassifier(
                    max_iter=100, max_leaf_nodes=15, random_state=seed), shortcut_features,
                    train, heldout, labels, roles)]
    threshold = config['shortcut_max_auroc']
    max_shortcut = max(item['pooled_auroc'] for item in shortcut)
    result = dict(cohort=cohort, train_rows=int(train.sum()), evaluation_rows=int(heldout.sum()),
                  seed=seed, sklearn_version=sklearn.__version__, semantic=semantic, shortcuts=shortcut,
                  semantic_pass=semantic['pooled_auroc'] >= config['semantic_min_auroc'],
                  shortcut_pass=max_shortcut <= threshold, compared_shortcut_auroc=max_shortcut,
                  decision_metric='pooled evaluation AUROC', cache_sha256=file_hash(args.cache),
                  config_sha256=file_hash(args.config), elapsed_seconds=perf_counter() - start,
                  visible_fields='constant 8x3x224x224 / target 8Hz; relative first-order pixel-residual energy, active fraction, exact-zero repeat indicator, cadence changes and parity; no original PTS, path, source dimensions, or codec metadata')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
