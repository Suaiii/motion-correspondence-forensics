"""Read-only A-R5 v2 closeout, from the server project root. Prints JSON only."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
from itertools import product
import json
import os
from pathlib import Path
import sys
import tarfile
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

import ar5_recheck as audit
import ar5_tables as tables
from ar5_recheck import ARMS, DIRS, ROLES, SEEDS, check


RECORD = Path("research/records/2026-12-04-snn-propagation")
COMMIT = "819368f635f40631651e28441e9afe6faa809752"
ARCHIVE = "4244752895540fc2eb79416dc6893b84f2d925097337d480b14d2c813d30396c"
APPROVED = "319a9cd04e3a79a6f79eb8e691519cf80aa1794c"
PARTS = ("train", "calibration", "development_test")


def sha(path, expected=None):
    with path.open("rb") as fp:
        value = hashlib.file_digest(fp, "sha256").hexdigest()
    check(expected is None or expected == value, f"SHA-256 mismatch {path}")
    return value


def read(path):
    return json.loads(path.read_text())


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


def provenance(root):
    manifest = read(root / "snapshot.json")
    check(manifest["commit"] == COMMIT and manifest["archive_sha256"] == ARCHIVE, "archive anchor")
    archive = root / "snapshot.tar"
    sha(archive, ARCHIVE)
    with tarfile.open(archive) as tar:
        check(tar.pax_headers["comment"] == COMMIT, "git archive commit")
        members = [m for m in tar if m.isfile()]
        for item in members:
            check(tar.extractfile(item).read() == (root / "snapshot" / item.name).read_bytes(), item.name)
    docs = root / "snapshot" / RECORD
    config = docs / "mechanism-a/AR5_CONFIG_20261221.json"
    sha(config, manifest["config_sha256"])
    cfg = read(config)
    check(cfg["approved_commit"] == APPROVED and root.resolve() == Path(cfg["run"]).resolve(), "run")
    rules = docs / "joint-ab/ar5-b9/ROUND.json"
    handoff = docs / "joint-ab/ROUND_TRANSFER_20261215.json"
    sha(rules, cfg["round_sha256"])
    sha(handoff, cfg["handoff_sha256"])
    spec = read(rules)
    ref = rules.with_name("B4_D_REFERENCE.json")
    sha(ref, spec["reference_sha256"])
    shared = read(handoff)["read_only"]
    b4 = Path(shared["input_run"])
    metadata = Path(shared["b4_archive"])
    sha(metadata, shared["b4_receipt_sha256"])
    anchor = read(metadata)
    sha(Path(shared["helper"]), shared["helper_sha256"])
    old_config = b4 / RECORD / "optimization-b/B4_CONFIG.json"
    sha(old_config, shared["b4_config_sha256"])
    old = read(old_config)
    sha(b4 / "frozen-trainer/OVERNIGHT_TRAIN_CONFIG_20261213.json", old["train_config_sha256"])
    for name in ("views.json", "dependencies.sha256"):
        sha(b4 / name, anchor["cloud_sha256"][name])
    dependencies = (b4 / "dependencies.sha256").read_text().splitlines()
    for line in dependencies:
        expected, name = line.split(maxsplit=1)
        sha(Path(name.lstrip("*")), expected)
    check(len(dependencies) == 144, "B4 dependencies")
    baseline = read(root / "reference.json")
    reference_check = read(rules.with_name("CLOUD_CHECK.json"))
    check(all(baseline[k] == v for k, v in reference_check.items()), "historical reference check")
    info = dict(approved_commit=APPROVED, **manifest, snapshot_files=len(members),
                frozen_config=cfg, baseline=baseline, cache_sha256=shared["dense_sha256"],
                qualification_sha256=old["qualification_sha256"], indices=shared["source_index"],
                b4_receipt_sha256=shared["b4_receipt_sha256"], b4_config_sha256=shared["b4_config_sha256"],
                dependencies_sha256=sha(b4 / "dependencies.sha256"), views_sha256=sha(b4 / "views.json"),
                training_config_sha256=old["train_config_sha256"])
    return info, read(ref), b4, shared


def inventory(meta, b4, shared):
    cache = Path(shared["dense"])
    ledger = cache.with_name("qualification.jsonl")
    sha(cache, meta["cache_sha256"])
    sha(ledger, meta["qualification_sha256"])
    dense = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
    check(dense["residual"].shape == (4597, 8, 7, 14, 14) and dense["source"]["exact_grid"], "7 channels")
    with ledger.open() as stream:
        by_id = {row["sample_id"]: row for row in map(json.loads, stream) if row["eligible"]}
    views = {row["row"]: row for row in read(b4 / "views.json")["rows"]}
    check(len(views) == 4576 == len({v["sample_id"] for v in views.values()}), "view coverage")
    for i, view in views.items():
        row = dense["rows"][i]
        entry = by_id[view["sample_id"]]
        check(all(entry[k] == value for k, value in row.items()), f"native ledger {i}")
        check(view["role"] == row["archive_role"] and view["media_sha256"] == entry["expected_sha256"]
              and view["native_pts"] == entry["dense_pts"] and view["time_base"] == entry["stream"]["time_base"]
              and view["window_start_pts"] == entry["window_start_pts"]
              and view["label"] == int(view["role"] != "real")
              and all(view[k] == row[k] for k in ("sample_id", "ancestor_id", "split", "label")), f"view {i}")
    splits = {s: sorted(i for i, v in views.items() if v["split"] == s) for s in PARTS}
    check([len(rows) for rows in splits.values()] == [1197, 400, 2979], "split sizes")
    overlaps = {}
    for key in ("sample_id", "ancestor_id", "media_sha256", "original_rgb_sha256"):
        groups = [{views[i][key] for i in ids} for ids in splits.values()]
        overlaps[key] = sum(map(len, groups)) - len(set.union(*groups))
        check(overlaps[key] == 0, f"cross-split identity {key}")
    for (split, ids), n in zip(splits.items(), (399, 400, 993), strict=True):
        roles = ROLES[:1] if split == "calibration" else ROLES
        check(len({views[i]["ancestor_id"] for i in ids}) == n and all(
            len({views[i]["ancestor_id"] for i in ids if views[i]["role"] == role}) == n
            for role in roles), f"role membership {split}")
    panels = {}
    for name, spec in shared["source_index"].items():
        path = Path(shared["panel_path"]) / spec["file"]
        sha(path, spec["sha256"])
        ids = np.load(path, allow_pickle=False)
        check(hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == spec["le_i64"]
              and len(set(ids)) == 3*int(name), "panel rows")
        panels[int(name)] = ids.tolist()
    check(set(panels[989]) < set(panels[993]) and panels[993] == splits["development_test"], "panel nesting")
    return views, splits, panels, overlaps


@lru_cache(maxsize=None)
def alternatives(p, q):
    """Enumerate equal-length offsets independently, excluding the real target."""
    y, x = divmod(p, 14)
    size = (q // 14 - y)**2 + (q % 14 - x)**2
    return [14 * (y + dy) + x + dx for dy, dx in product(range(-2, 3), repeat=2)
            if 0 <= y + dy < 14 and 0 <= x + dx < 14 and dy**2 + dx**2 == size
            and 14 * (y + dy) + x + dx != q]


def verify_fields(root, meta, views, splits):
    cfg = meta["frozen_config"]
    evidence, motion = {}, {}
    for phase, rows in (("train", splits["train"]),
                        ("evaluation", splits["calibration"] + splits["development_test"])):
        folder = root / phase
        receipt = read(folder / "complete.json")
        ident = receipt["identity"]
        check(ident["commit"] == COMMIT and ident["config_sha256"] == meta["config_sha256"]
              and ident["views_sha256"] == meta["views_sha256"] and ident["phase"] == phase, "field seal")
        stats = folder / "per-row.json"
        cache = folder / "fields.npz"
        sha(stats, receipt["stats_sha256"])
        sha(cache, receipt["field_sha256"])
        reports = read(stats)
        with np.load(cache, allow_pickle=False) as data:
            check(np.array_equal(data["rows"], rows) and [v["row"] for v in reports] == rows, "field join")
            aligned, sham, valid = (data[name] for name in ("aligned", "sham", "valid"))
        check(aligned.shape == sham.shape == valid.shape == (len(rows), 6, 196)
              and aligned.dtype == sham.dtype == np.uint8 and valid.dtype == np.bool_
              and max(aligned.max(), sham.max()) < 196, "field shape and domain")
        moved = aligned != np.arange(196)
        check(np.all(~moved | valid) and np.array_equal(moved, sham != np.arange(196)), "mask fallback")
        for i, row in enumerate(rows):
            info, view = reports[i], views[row]
            check(info["role"] == view["role"] and info["split"] == view["split"]
                  and info["moved"] == moved[i].sum() and info["reliable"] == valid[i].sum()
                  and info["sham_changed"] == (aligned[i] != sham[i]).sum(), f"field totals {row}")
            salt = cfg["matcher"]["sham_salt"] + "|" + view["sample_id"]
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(salt.encode()).digest()[:16], "little"))
            length = 0.
            for t, p in zip(*np.nonzero(moved[i]), strict=True):
                q = int(aligned[i, t, p])
                dy, dx = q // 14 - p // 14, q % 14 - p % 14
                check(max(abs(dy), abs(dx)) <= 2, f"radius {row}")
                length += np.hypot(dy, dx)
                choices = alternatives(int(p), q)
                other = rng.choice(choices) if choices else q
                check(sham[i, t, p] == other, f"sham {row}")
            check(abs(length / 1176 - info["mean_displacement"]) < 1e-12, f"displacement {row}")
            motion[row] = info
        evidence[phase] = dict(receipt_sha256=sha(folder / "complete.json"),
                               **{k: receipt[k] for k in ("field_sha256", "stats_sha256", "match_seconds",
                                                         "source_seconds", "wall_seconds", "free_bytes")})
        if phase == "train":
            check(receipt["passes_coverage"], "coverage gate")
    summaries = {}
    for split, rows in splits.items():
        for role in ROLES:
            group = [motion[i] for i in rows if views[i]["role"] == role]
            if not group:
                continue
            totals = {key: sum(x[key] for x in group) for key in
                      ("moved", "reliable", "cycle_mismatch", "static_suspect", "sham_changed")}
            means = {k: float(np.mean([x[k] for x in group if x[k] is not None]))
                     for k in ("raw_mae", "raw_rgb_mae", "match_residual", "mean_displacement")}
            coverage = totals["moved"] / (len(group) * 1176)
            check(split != "train" or coverage >= .01, "training coverage")
            summaries[f"{split}|{role}"] = dict(clips=len(group), positions=len(group)*1176,
                zero_moved_clips=sum(x["moved"] == 0 for x in group), coverage=coverage, **totals, **means)
    evidence["split_role"] = summaries
    return motion, evidence


def invocation(root, name, helper=None):
    call, = read(root / "logs" / (name + ".json"))["invocations"]
    cmd = call["command"]
    gpu = helper is not None
    check(call["exit_code"] == 0 and bool(call["gpu_uuid"]) == ("gpu-exec" in cmd) == gpu, name)
    if gpu:
        check(cmd[2:5] == [helper, "gpu-exec", "--"] and cmd.count("gpu-exec") == 1, "lock")
        check("-".join([*cmd[-3:], cmd[-4]]) == name, "worker arguments")
    return dict(exit_code=0, wall_s=call["wall_seconds"], wait_s=call["gpu_wait_seconds"])


def read_scores(path, seal, splits):
    for file, field in (("complete.json", "receipt"), ("latest.pt", "checkpoint"), ("scores.npz", "scores")):
        sha(path / file, seal[field + "_sha256"])
    with np.load(path / "scores.npz", allow_pickle=False) as data:
        for field, split in (("cal_indices", "calibration"), ("dev_indices", "development_test")):
            check(np.array_equal(data[field], splits[split]), f"global indices {path}")
        cal, dev = data["calibration"], data["original"]
        check(cal.shape == (400,) and dev.shape == (2979,) and np.isfinite(cal).all()
              and np.isfinite(dev).all(), f"score shape or finiteness {path}")
        return cal, dict(zip(data["dev_indices"].tolist(), dev, strict=True))


def endpoints(root, b4, shared, ref, meta, fields, splits, report):
    scores, trained, pilots = {}, {}, {}
    first = read(root / "first-block.json")["endpoints"]
    admissions = read(root / "pilot-admission.json")
    for seed, d, arm in product(SEEDS, DIRS, ARMS):
        tag = f"{seed}-{d}-{arm}"
        base, name = tag + "-D", tag + "-aligned"
        expected = ref["endpoints"][base]
        seals = report["endpoints"]
        check(all(expected[k] == v for k, v in seals[base].items()), "B4 D reference")
        scores[base] = read_scores(b4 / "models" / base, expected, splits)
        folder = root / "models" / name
        scores[name] = read_scores(folder, seals[name], splits)
        cell = read(folder / "complete.json")
        backend = "triton" if arm == "i1d1" else "torch"
        ident = dict(commit=COMMIT, config_sha256=meta["config_sha256"], seed=seed, direction=d, arm=arm,
                     order=expected["order"], lr=expected["lr"], backbone="B4 D O", backend=backend,
                     train_fields_sha256=fields["train"]["field_sha256"])
        aligned = dict(**ident, method="aligned", evaluation_fields_sha256=fields["evaluation"]["field_sha256"])
        check(cell["identity"] == aligned and cell["initial_sha256"] == expected["initial_sha256"]
              and cell["steps"] == 612 and cell["visits"] == 38560 and cell["roundtrip"]
              and cell["threshold_changes"] == cell["prediction_max_abs_delta"] == 0, f"training {tag}")
        check(cell["cutoffs"] == [float(np.sort(scores[name][0])[-rank]) for rank in (21, 5)], name)
        replay = read(folder / "baseline-replay.json")
        check(replay["identity"] == aligned and replay["b4_checkpoint_sha256"] == expected["checkpoint_sha256"]
              and replay["dev_flips"] == replay["cal_flips"] == [0, 0] and replay["max_abs_delta"] <= 1e-5
              and replay["cutoffs"] == [float(np.sort(scores[base][0])[-rank]) for rank in (21, 5)], base)
        # Re-open the actual terminal checkpoint on CPU, independently of the worker receipt.
        last = torch.load(folder / "latest.pt", weights_only=True, map_location="cpu", mmap=True)
        check(last["identity"] == aligned and last["initial"] == expected["initial_sha256"]
              and last["step"] == 612 and last["visits"] == 38560 and last["next_batch"] is None
              and last["roundtrip"] and last["series"] == cell["training_curve"]
              and [p[0] for p in last["series"]] == [4, 100, 200, 300, 400, 500, 600, 612]
              and {int(k.split(".")[1]) for k in last["model"] if k.startswith("blocks.")} == set(range(8))
              and last["model"]["log_tau"].shape == last["model"]["log_threshold"].shape == (7,)
              and last["model"]["auxiliary_head.weight"].shape == (1, 256), f"checkpoint {name}")
        run = invocation(root, name, shared["helper"])
        data = {k: cell[k] for k in ("compute_seconds", "input_io_seconds", "checkpoint_io_seconds",
                                    "source_io_seconds", "evaluation_seconds", "service_seconds", "throughput",
                                    "peak_bytes", "free_bytes", "resumed")}
        check(abs(cell["throughput"] * (cell["compute_seconds"] + cell["input_io_seconds"]) - 38560) < 1e-8,
              "throughput denominator")
        trained[name] = dict(**seals[name], **run, **data, backend=backend,
                             baseline_replay_sha256=sha(folder / "baseline-replay.json"),
                             baseline_max_abs_delta=replay["max_abs_delta"])
        if seed == 101:
            check(first[tag] == dict(seal_sha256=seals[name]["receipt_sha256"], receipt=cell), "first block")
            pilot = tag + "-pilot"
            p = root / "models" / pilot / "complete.json"
            diag = read(p)
            check(admissions[f"{d}-{arm}"] == dict(seal_sha256=sha(p), receipt=diag)
                  and diag["identity"] == dict(**ident, method="pilot")
                  and diag["clips"] == 798 and diag["identity_max_abs_delta"] == 0, f"pilot {tag}")
            roles = ("real", ROLES[1 if d == "H" else 2])
            for mode, count in (("aligned", "moved"), ("sham", "sham_changed")):
                part = diag["diagnostic"][mode]
                changed = sum(fields["split_role"]["train|" + role][count] for role in roles)
                check(part["changed_cells"] == changed > 0 and part["changed_logits"] > 0, f"pilot {mode}")
            pilots[pilot] = dict(**invocation(root, pilot, shared["helper"]), receipt_sha256=sha(p),
                                  **{k: v for k, v in diag.items() if k != "identity"})
    check({p.name for p in (root / "models").iterdir()} == set(trained) | set(pilots), "extra model")
    return scores, trained, pilots


def queue(root, trained, pilots, meta):
    outcome = read(root / "queue-exit.json")
    check(outcome["exit_code"] == 0 and outcome["aligned"] == 12 and outcome["sham"] == 0
          and outcome["status"] == "stopped_common_screen", "queue outcome")
    cpu = {name: invocation(root, name) for name in
           ("prepare-train", "prepare-evaluation", "aligned-analysis", "aligned-audit")}
    gpu = [*pilots.values(), *trained.values()]
    compute = sum(x["compute_seconds"] + x["input_io_seconds"] for x in trained.values())
    wait = sum(x["wait_s"] for x in gpu)
    service = sum(x["service_seconds"] for x in gpu)
    wall = sum(x["wall_s"] for x in gpu)
    stamps = {p: iso((root / p).stat().st_mtime) for p in (
        "snapshot.tar", "train/complete.json", "pilot-admission.json", "evaluation/complete.json",
        "first-block.json", "aligned-analysis.json", "aligned-audit.json")}
    stamps["queue_exit"] = iso(outcome["ended_unix"])
    check(list(stamps.values()) == sorted(stamps.values()), "stage order")
    minimum = min([x["free_bytes"] for x in trained.values()]
                  + [read(root / p / "complete.json")["free_bytes"] for p in ("train", "evaluation")])
    check(minimum >= meta["frozen_config"]["min_free_bytes"], "disk reserve")
    return dict(**outcome, utc=stamps, cpu=cpu, gpu_exec_calls=len(gpu), wait_s=wait, worker_service_s=service,
                gpu_commands_wall_minus_wait_s=wall - wait,
                all_commands_wall_s=wall + sum(x["wall_s"] for x in cpu.values()),
                updates=612 * len(trained), visits=38560 * len(trained), training_with_input_s=compute,
                clips_per_training_s=38560 * len(trained) / compute,
                score_and_reload_s=sum(x["evaluation_seconds"] for x in trained.values()),
                peak_allocated_bytes=max(x["peak_bytes"] for x in gpu), min_reported_free_bytes=minimum,
                endpoint_bytes=sum(p.stat().st_size for p in (root / "models").rglob("*") if p.is_file()))


def main(root):
    start = perf_counter()
    torch.set_num_threads(1)
    meta, ref, b4, shared = provenance(root)
    views, splits, panels, overlaps = inventory(meta, b4, shared)
    motion, fields = verify_fields(root, meta, views, splits)
    analysis = root / "aligned-analysis.json"
    sha(analysis, tables.ANALYSIS_SHA)
    expected = read(analysis)
    check(expected["commit"] == COMMIT and expected["config_sha256"] == meta["config_sha256"]
          and expected["training_methods"] == ["D", "aligned"]
          and expected["bootstrap"] == dict(draws=4000, seed=5107103, paired=True), "analysis identity")
    original = read(root / "aligned-audit.json")
    check(original["status"] == "pass" and original["analysis_sha256"] == tables.ANALYSIS_SHA, "v2 audit")
    scores, trained, pilots = endpoints(root, b4, shared, ref, meta, fields, splits, expected)
    resources = queue(root, trained, pilots, meta)
    validation = audit.verify(scores, views, panels, motion, expected)
    exports = {}
    for name in tables.TABLES:
        stream = io.StringIO()
        tables.emit(analysis.read_bytes(), name, stream)
        raw = stream.getvalue().encode()
        exports[name] = dict(rows=raw.count(b"\n") - 1, sha256=hashlib.sha256(raw).hexdigest())
    hashes = {p.name: sha(p) for p in map(Path, (__file__, audit.__file__, tables.__file__))}
    return dict(run=str(root), provenance=meta, cross_split_overlap=overlaps, fields=fields,
                pilots=pilots, trained=trained, resources=resources, exports=exports,
                queue_audit=dict(**original, receipt_sha256=sha(root / "aligned-audit.json")),
                cpu_recheck=dict(**validation, script_sha256=hashes, seconds=perf_counter() - start,
                                 python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(main(parser.parse_args().run), indent=2, allow_nan=False))
