"""Score the archived joint detector and its auxiliary head on the same cache."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate import auc
from model import Detector
from run import ARMS, FEATURES, audit_rows, digest


def summarize(scores, labels, generators, calibration):
    real_scores = scores[(labels == 0) & ~calibration]
    groups = sorted({g for g, label in zip(generators, labels) if label == 1})
    fakes = {g: scores[(generators == g) & (labels == 1) & ~calibration] for g in groups}
    aucs = {g: auc(real_scores.tolist(), values.tolist()) for g, values in fakes.items()}
    thresholds = {}
    ordered = np.sort(scores[calibration])
    for alpha in (.01, .05):
        cut = ordered[int(np.ceil((1 - alpha) * len(ordered))) - 1]
        thresholds[str(alpha)] = dict(threshold=float(cut), fpr=float((real_scores > cut).mean()),
                                      recall={g: float((v > cut).mean()) for g, v in fakes.items()})
    return dict(generator_macro_auc=float(np.mean(list(aucs.values()))),
                worst_generator_auc=min(aucs.values()), auc_by_generator=aucs,
                thresholds=thresholds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:4])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    rows = data["rows"]
    audit_rows(rows)
    ids = torch.tensor([i for i, r in enumerate(rows) if r["condition"] == "original"
                        and (r["split"] == "development_test" or
                             (r["split"] == "calibration" and r["label"] == 0))])
    selected = [rows[i] for i in ids.tolist()]
    labels = np.array([r["label"] for r in selected])
    generators = np.array([r["generator"] or "" for r in selected])
    calibration = np.array([r["split"] == "calibration" for r in selected])
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(cache_sha256=digest(args.cache), calibration_n=int(calibration.sum()),
                  real_n=int(((labels == 0) & ~calibration).sum()), fake_n=int((labels == 1).sum()),
                  archive_seed=args.archive.name, device=args.device, arms={})
    for arm in args.arms:
        started = perf_counter()
        weights = args.archive / f"{arm}.pt"
        model = Detector(integrate=arm.startswith("i1"), discrete=arm.endswith("d1"),
                         video_dim=data["video"].shape[-1], dense_reference=arm == "ann_reference")
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        model.eval().to(args.device)
        observed = {"logit": [], "auxiliary": []}
        with torch.inference_mode():
            for batch in ids.split(args.batch_size):
                output = model(*(data[name][batch].to(args.device) for name in FEATURES))
                for key in observed:
                    observed[key].extend(output[key].tolist())
        with (args.output / f"{arm}.jsonl").open("x") as handle:
            for index, row in enumerate(selected):
                handle.write(json.dumps(dict(row, **{key: value[index] for key, value in observed.items()})) + "\n")
        measurements = {key: summarize(np.array(values), labels, generators, calibration)
                        for key, values in observed.items()}
        report["arms"][arm] = dict(weights_sha256=digest(weights), seconds=perf_counter()-started,
                                   predictions_sha256=digest(args.output / f"{arm}.jsonl"), **measurements)
        print(arm, {k: v["generator_macro_auc"] for k, v in measurements.items()}, flush=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
