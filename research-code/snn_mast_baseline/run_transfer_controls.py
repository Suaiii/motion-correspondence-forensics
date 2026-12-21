"""CPU-only B4/B6 readout comparison. Run from the original project root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import event_lag
from real_residual import require, measure
from transfer_heads import fit_direction, score_head


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def read(path, checksum=None):
    if checksum is not None:
        require(sha(path) == checksum, f"Unrecognized artifact: {path.name}")
    return json.loads(path.read_text(encoding="utf8"))


def save(path, item):
    payload = json.dumps(item, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf8") as stream:
        stream.write(payload + "\n")
    return sha(path)


def resolve_rows(cfg, source):
    spec = cfg["sources"]["dense"]
    file = Path(spec["path"])
    receipt = read(file.parent / "summary.json", spec["summary_sha256"])
    require(sha(file) == spec["sha256"] == receipt["dense_cache_sha256"], "dense identity")
    q = file.parent / "qualification.jsonl"
    require(sha(q) == spec["qualification_sha256"] == receipt["qualification_sha256"], "qualification")
    data = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
    rows = data["rows"]
    grid = data["residual"].numpy()
    require(grid.dtype == np.float32 and list(grid.shape) == spec["residual_shape"]
            and len(rows) == len(grid), "dense contract")
    sample_ids = [r["sample_id"] for r in rows]
    ordered = hashlib.sha256(json.dumps(sample_ids, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    require(ordered == receipt["ordered_sample_id_sha256"] and all(sample_ids)
            and len(set(sample_ids)) == len(rows), "sample order")
    # The producer stores all qualification attempts in request order. Only complete
    # ancestors enter the cache, sorted by ancestor and then by role.
    attempts = [json.loads(line) for line in q.read_text().splitlines()]
    require(len(attempts) == len({r["sample_id"] for r in attempts}) == 4600
            and len({r["ancestor_id"] for r in attempts if not r["eligible"]}) == 1,
            "qualification population")
    qualified = sorted((r for r in attempts if r["eligible"]),
                       key=lambda r: (r["ancestor_id"], r["archive_role"]))
    require([r["sample_id"] for r in qualified] == sample_ids, "qualified cache order")
    fields = cfg["population"]["join"]["verify_against_manifests"] + [
        "dense_decoded_sha256", "dense_ordinals", "dense_pts"]
    for row, item in zip(rows, qualified, strict=True):
        require(all(row[k] == item[k] for k in fields) and item["eligible"], "media identity")
        require(len(row["expected_sha256"]) == 64 and row["ancestor_id"]
                and row["label"] == int(row["archive_role"] != "real"), "media or label")
    roles = cfg["population"]["role_order"]
    cal, dev = (np.asarray(source[k]) for k in ("cal", "dev"))
    require(len(set(cal)) == len(cal) == 400 and len(set(dev)) == len(dev) == 2979
            and all(0 <= i < len(rows) for i in [*cal, *dev]), "calibration or development indices")
    require(all(rows[i]["archive_role"] == "real" and rows[i]["split"] == "calibration" for i in cal)
            and len({rows[i]["ancestor_id"] for i in cal}) == 400, "calibration identity")
    small, large = [np.asarray(source["layouts"][str(n)]) for n in (989, 993)]
    require(large.shape == (3, 993) and small.shape == (3, 989)
            and set(large.ravel()) == set(dev), "development layout")
    extra = large[:, ~np.isin(large[0], small[0])]
    panel = np.concatenate((small, extra), axis=1)
    require(panel.shape == (3, 993) and set(map(tuple, large.T)) == set(map(tuple, panel.T))
            and len({rows[i]["ancestor_id"] for i in panel[0]}) == 993, "nested roles")
    for triad in panel.T:
        require([rows[i]["archive_role"] for i in triad] == roles
                and len({rows[i]["ancestor_id"] for i in triad}) == 1
                and all(rows[i]["split"] == "development_test" for i in triad), "development ancestry")
    position = {idx: j for j, idx in enumerate(dev)}
    pos = np.array([[position[i] for i in group] for group in panel])
    training = {}
    for direction, role in zip(("H", "W"), roles[1:], strict=True):
        ref = source["models"][f'101-{direction}-i1d1-D']
        ids = np.asarray(ref["train"])
        require(len(set(ids)) == len(ids) == 798 and digest(ids) == ref["train_sha256"]
                and all(0 <= i < len(rows) and rows[i]["split"] == "train" for i in ids)
                and [rows[i]["label"] for i in ids] == ref["labels"], "training rows")
        real, fake = [{rows[i]["ancestor_id"]: j for j, i in enumerate(ids)
                       if rows[i]["archive_role"] == r} for r in ("real", role)]
        require(len(real) == len(fake) == 399 and real.keys() == fake.keys(), "ancestor pairs")
        pairs = np.array([[real[a], fake[a]] for a in sorted(real)])
        training[direction] = ids, pairs
    groups = [set.union(*(set(ids) for ids, _ in training.values())), cal, dev]
    for key in ("ancestor_id", "expected_sha256"):
        sets = [{rows[i][key] for i in group} for group in groups]
        require(sum(map(len, sets)) == len(set.union(*sets)), f"split overlap: {key}")
    require(len(groups[0]) == 1197, "direction overlap")
    return grid, training, cal, panel, pos, dict(ordered_ids=ordered, panel=digest(panel),
        training={d: digest(ids) for d, (ids, _) in training.items()}, calibration=digest(cal),
        missing_full_encoding_history=True, verified_rows=len(rows), dev_ancestor_count=993,
        qualification_attempts=len(attempts), ineligible=len(attempts)-len(qualified),
        order_reconstructed=True, matched_fields=fields)


def stage(folder, name, spec, record):
    meta = read(folder / f"{name}.json")
    file = folder / f"{name}.npz"
    require(meta["cell"] == folder.name and meta["input_sha256"] == spec["inputs_sha256"]
            and meta["data_sha256"] == sha(file), f"{folder.name}/{name}: provenance")
    if name in ("train", "heldout"):
        require(meta["checkpoint_sha256"] == record["checkpoint_sha256"]
                and meta["gate_tokens"] == ["batch", 8, 196, 256]
                and meta["probe_outputs"] == ["batch", 256], "frozen feature identity")
    with np.load(file, allow_pickle=False) as data:
        arrays = dict(data)
    require(all(np.isfinite(a).all() for a in arrays.values()), f"nonfinite: {name}")
    return arrays, meta


def load_training(cfg, src, training):
    b4, b6 = (cfg["sources"][k] for k in ("b4", "b6"))
    pop = cfg["population"]
    weights, features, receipts = [], {"H": {}, "W": {}}, {}
    require(pop["seeds"][0] == pop["preflight_seed"] and len(src["models"]) == 56,
            "endpoint count or preflight")
    for seed in pop["seeds"]:
        for direction, (ids, _) in training.items():
            matched = []
            for arm in pop["arms"]:
                name = f"{seed}-{direction}-{arm}-D"
                record = src["models"][name]
                ref = src["models"][f"101-{direction}-i1d1-D"]
                require(all(record[key] == ref[key] for key in ("labels", "train", "train_sha256")),
                        f"training row drift: {name}")
                old = Path(b4["root"]) / "models" / name
                end = read(old / "complete.json")
                plan = read(old / "schedule.json", record["schedule_sha256"])
                identity = dict(seed=seed, arm=arm, direction=direction, regime="D",
                                config_sha256=b4["config_sha256"], view_order="original-only")
                require(all(plan[k] == end[k] == v for k, v in identity.items())
                        and end["steps"] == b4["steps"] and end["visits"] == b4["visits"]
                        and end["short_visits"] == 0 and plan["short_by_row"] == {}
                        and set(map(int, plan["visits_by_row"])) == set(ids)
                        and sum(plan["visits_by_row"].values()) == b4["visits"]
                        and plan["order_sha256"] == end["order"], f"training schedule: {name}")
                matched.append({k: v for k, v in plan.items() if k not in ("arm", "backend")})
                for key, file in (("checkpoint_sha256", "latest.pt"), ("scores_sha256", "scores.npz")):
                    require(sha(old / file) == end[key] == record[key], f"{name}/{file}: identity")
                weights.append(end["checkpoint_sha256"])
                folder = Path(b6["root"]) / "models" / name
                train, receipt = stage(folder, "train", b6, record)
                require(np.array_equal(train["indices"], ids) and receipt["train_sha256"] == digest(ids)
                        and receipt["z_linear_max_delta"] == 0 and train["Z"].dtype == np.float32
                        and train["Z"].shape == (798, 256), f"training features: {name}")
                features[direction][seed, arm] = train["Z"]
                receipts[name] = receipt
            require(matched[0] == matched[1], f"unmatched schedules: {seed} {direction}")
        if seed == pop["preflight_seed"]:
            print("Training preflight: both directions, matched arms, seed", seed, flush=True)
    require(hashlib.sha256("".join(weights).encode()).hexdigest() == b4["weight_digest"]
            == src["weight_sha256"], "weight set mismatch")
    return features, receipts


def load_heldout(cfg, src, name, train_receipt):
    spec = cfg["sources"]["b6"]
    folder = Path(spec["root"]) / "models" / name
    item = src["models"][name]
    held, meta = stage(folder, "heldout", spec, item)
    scored, score_meta = stage(folder, "scores", spec, item)
    fit, fit_meta = stage(folder, "fit", spec, item)
    require(meta["model_state_sha256"] == train_receipt["model_state_sha256"]
            and score_meta["fit_sha256"] == fit_meta["data_sha256"] == meta["fit_sha256"]
            and score_meta["heldout_sha256"] == meta["data_sha256"]
            and fit_meta["training_feature_sha256"] == train_receipt["data_sha256"], "B6 chain")
    old_file = Path(cfg["sources"]["b4"]["root"]) / "models" / name / "scores.npz"
    with np.load(old_file, allow_pickle=False) as old:
        for tag, original in (("cal", "calibration"), ("dev", "original")):
            ids = f"{tag}_indices"
            key = f"O_{tag}"
            require(all(np.array_equal(data[ids], src[tag]) for data in (held, scored, old))
                    and np.array_equal(held[key], scored[key]) and np.array_equal(held[key], old[original])
                    and meta[tag]["threshold_flips"] == 0 and meta[tag]["hook_max_delta"] == 0
                    and meta[tag]["z_linear_max_delta"] == 0, f"heldout replay {name}/{tag}")
            require(held[f"Z_{tag}"].dtype == np.float32
                    and held[f"Z_{tag}"].shape == (len(src[tag]), 256), "projection shape")
            keep, mean, scale, w = (fit["Z_" + field] for field in ("keep", "mean", "scale", "coefficients"))
            x = (held[f"Z_{tag}"][:, keep].astype(float) - mean) / scale
            np.testing.assert_allclose(np.column_stack((np.ones(len(x)), x)) @ w,
                                       scored[f"Z_{tag}"], atol=1e-9, rtol=1e-9)
    return held, scored


def amplitude(grid, indices):
    return event_lag.encode(grid[indices], dict(threshold=.5, permutation=[0, 3, 1, 5, 2, 4]))["amplitude"]


def heads(result, endpoint=None):
    """Flatten one family without copying A fits into each training endpoint."""
    def get(group):
        return group["A"] if endpoint is None else group["Z"][endpoint]

    values = {**get(result["primary"]), **get(result["native"])}
    if endpoint is None:
        values.update(result["historical"])
    for key, group in (("rank2", result["rank_sensitivity"]),
                       ("low", result["penalty_sensitivity"][.001]),
                       ("high", result["penalty_sensitivity"][.02])):
        if group is not None:
            values.update({f"{method}_{key}": head for method, head in get(group).items()})
    for label, suffix in (("conditioned", "pseudo"), ("global", "global")):
        for j, group in enumerate(result["pseudo_pair"][label + "_heads"].values()):
            for method, head in get(group).items():
                values[f"{method.removesuffix('_pseudo')}_{suffix}_{j}"] = head
    return values


def fit_all(cfg, training, features, grid, out):
    coefficients, groups, notes = {}, {}, {}
    for direction, (ids, pairs) in training.items():
        # A codec tag is not an encoding history. Unknown strata must remain fixed.
        require(cfg["policy"]["no_verified_encoding_history"], "update verified stratum bindings first")
        result = fit_direction(amplitude(grid, ids), features[direction], pairs, None, cfg)
        bank = {end: heads(result, end) for end in (None, *features[direction])}
        groups[direction] = bank
        maxima, steps = [], []
        for endpoint, methods in bank.items():
            label = "shared" if endpoint is None else f"{endpoint[0]}_{endpoint[1]}"
            for method, head in methods.items():
                key = f"{direction}__{label}__{method}"
                coefficients[key + "__center"] = head.center
                coefficients[key + "__weights"] = head.weights
                coefficients[key + "__fit"] = np.array([head.n_weights, head.loss, head.gradient_inf, head.iterations])
                maxima.append(head.gradient_inf)
                steps.append(head.iterations)
        pseudo = result["pseudo_pair"]
        for kind in ("conditioned", "global"):
            for seed, mapping in pseudo[kind + "_maps"].items():
                coefficients[f"{direction}__{kind}__{seed}"] = mapping
        notes[direction] = dict(k=result["k"], k_sensitivity=result["k_sensitivity"],
            max_fit_gradient=float(max(maxima)), max_fit_steps=int(max(steps)),
            rank_A=result["rank"]["A56"], rank_Z={f"{s}-{a}": m for (s, a), m in result["rank"]["Z256"].items()},
            pseudo={k: pseudo[k] for k in ("qualified", "deranged_fraction", "status", "deranged_counts")},
            n_missing_strata=len(pseudo["missing_positions"]))
    np.savez_compressed(out / "trained.npz", **coefficients)
    seal = dict(trained_sha256=sha(out / "trained.npz"), diagnostics=notes)
    seal_sha = save(out / "train_seal.json", seal)
    print("Fits sealed:", seal_sha, {d: n["k"] for d, n in notes.items()}, flush=True)
    return groups, seal, seal_sha


def make_scores(cfg, source, grid, cal, pos, groups, training_meta, archive):
    dev = np.asarray(source["dev"])
    a_views = (amplitude(grid, cal), amplitude(grid, dev))
    scores = {}
    for seen, direction in enumerate(("H", "W"), 1):
        bank = groups[direction]
        shared = {method: (score_head(h, a_views[0]), score_head(h, a_views[1]))
                  for method, h in bank[None].items()}
        legacy = "A56_event_lag_pair_ridge"
        anchor = archive["heads"][f"{direction}_amplitude"]
        np.testing.assert_allclose(bank[None][legacy].weights, anchor["coefficients"], atol=1e-8, rtol=1e-8)
        actual = measure(*shared[legacy], pos[:, :989], seen, 21).mean(1)
        ref = archive["metrics"][direction]["original"]["amplitude"]
        np.testing.assert_allclose(actual, [ref[k] for k in ("fpr", "seen", "held", "equal5")], atol=1e-12, rtol=0)
        for arm in cfg["population"]["arms"]:
            gathered = {}
            for seed in cfg["population"]["seeds"]:
                name = f"{seed}-{direction}-{arm}-D"
                held, old = load_heldout(cfg, source, name, training_meta[name])
                cell = dict(shared)
                cell["O"] = held["O_cal"].astype(float), held["O_dev"].astype(float)
                cell["Z256_b6_point"] = old["Z_cal"], old["Z_dev"]
                for method, h in bank[seed, arm].items():
                    cell[method] = score_head(h, held["Z_cal"]), score_head(h, held["Z_dev"])
                for method, (c, v) in cell.items():
                    gathered.setdefault(method, []).append((c, v[pos]))
            for method, parts in gathered.items():
                scores[arm, direction, method] = tuple(np.stack(axis) for axis in zip(*parts))
    return scores


def compact(obj):
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items() if k != "per_seed"}
    return obj


def main():
    from transfer_eval import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    cfg = read(args.config)
    out = args.output
    require(out.parent.name == cfg["id"] and cfg["adopted"] and len(args.commit) == 40,
            "run identity")
    require(os.getenv("OPENBLAS_NUM_THREADS") == os.getenv("MKL_NUM_THREADS") ==
            os.getenv("OMP_NUM_THREADS") == "1" and os.getenv("CUDA_VISIBLE_DEVICES") == "",
            "use single-thread BLAS, hide CUDA")
    torch.set_num_threads(1)
    require(shutil.disk_usage(out.parent).free >= cfg["policy"]["minimum_free_bytes"], "space")
    out.mkdir(exist_ok=False)
    base = Path(__file__).parent
    history = args.config.parent.parent / "2026-12-20-transfer"
    spec = cfg["sources"]["b6"]
    src = read(Path(spec["root"]) / "inputs.json", spec["inputs_sha256"])
    analysis = read(Path(spec["root"]) / "analysis.json", spec["analysis_sha256"])
    require(analysis["input_sha256"] == spec["inputs_sha256"], "prior B6 analysis")
    grid, training, cal, panel, pos, joins = resolve_rows(cfg, src)
    features, training_meta = load_training(cfg, src, training)
    provenance = dict(run=cfg["id"], commit=args.commit, config_path=str(args.config),
        config_sha256=sha(args.config), protocol_commit="ff5e4825ee7f468f7892dfd42d59aa9738472baa",
        sources={name: sha(base / name) for name in ("event_lag.py", "real_residual.py",
            "transfer_heads.py", "transfer_eval.py", "run_transfer_controls.py")},
        joins=joins, runtime=dict(numpy=np.__version__, torch=str(torch.__version__), python=sys.version.split()[0]),
        endpoints=len(training_meta), backbone_updates=0, policy=cfg["policy"])
    save(out / "preflight.json", provenance)
    print("Checks passed, starting training-only CPU fits", flush=True)
    groups, seal, train_hash = fit_all(cfg, training, features, grid, out)
    scores = make_scores(cfg, src, grid, cal, pos, groups, training_meta, read(history / "input_result.json"))
    arrays = {"__".join((*key, tag)): value for key, pair in scores.items()
              for tag, value in zip(("cal", "dev"), pair, strict=True)}
    np.savez_compressed(out / "predictions.npz", **arrays, layout=panel, cal_indices=cal)
    require(sha(out / "train_seal.json") == train_hash
            and sha(out / "trained.npz") == seal["trained_sha256"], "training seal")
    print("Frozen predictions saved; starting paired evaluation", flush=True)
    coverage = all(row["pseudo"]["qualified"] for row in seal["diagnostics"].values())
    result = evaluate(scores, cfg, coverage)
    original = read(history / "result.json")["results"]
    for arm, arm_rows in result["methods"].items():
        for direction, methods in arm_rows.items():
            ref = original[f"{arm}/{direction}"]["original"]
            actual = methods["O"]["primary"]
            for key, old in (("actual_fpr", "fpr"), ("seen_recall", "seen"),
                             ("unseen_recall", "held"), ("equal_fpr_unseen_recall", "equal5_held")):
                require(abs(actual[key] - ref[old]) < 1e-12, "O archive mismatch")
    provenance.update(train_seal_sha256=train_hash, predictions_sha256=sha(out / "predictions.npz"),
                      evaluation_sha256=save(out / "evaluation.json", result))
    ranks = {}
    for direction, row in seal["diagnostics"].items():
        ranks[direction] = {k: v for k, v in row.items() if k not in ("rank_A", "rank_Z")}
        ranks[direction]["rank_A"] = row["rank_A"]["rank"]
        ranks[direction]["rank_Z"] = {key: spec["rank"] for key, spec in row["rank_Z"].items()}
    save(out / "result.json", dict(provenance=provenance, ranks=ranks, evaluation=compact(result)))
    print("Complete:", sha(out / "result.json"), flush=True)


if __name__ == "__main__":
    main()
