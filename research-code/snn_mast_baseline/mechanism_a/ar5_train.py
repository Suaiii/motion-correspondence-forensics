"""One B4-matched worker for replay, learning or checkpoint recovery."""

from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from ar5_inputs import B4, atomic, load_contract, report, require, sha, tensor_sha
from ar5_transport import CELLS, FIRST, IDENTITY, STEPS, TransportDetector
from b3_train import digest_state, new_model
from b4_protocol import DIRECTIONS, inputs, schedule
from p08_learning import score as original_score
from readout import read_json


def method_table(root, phase, method, n, snapshot):
    seal = read_json(root / phase / "complete.json")
    path = root / phase / "fields.npz"
    require(seal["identity"]["commit"] == snapshot["commit"] and
            seal["identity"]["config_sha256"] == snapshot["config_sha256"] and
            seal["field_sha256"] == sha(path), f"Position archive seal {phase}")
    with np.load(path, allow_pickle=False) as npz:
        rows, position = npz["rows"], npz[method]
    shape = (STEPS - FIRST, CELLS)
    require(position.dtype == np.uint8 and position.shape == (len(rows), *shape)
            and position.max() < CELLS and len(set(rows)) == len(rows), "Invalid position table")
    result = torch.full((n, *shape), 255, dtype=torch.uint8)
    result[rows] = torch.from_numpy(position)
    return result, seal["field_sha256"]


def logits(model, x, position, diagnostics=False, rates=False):
    temporal, observed = model.temporal_features(x, diagnostics, positions=position, block_rates=rates)
    return model.auxiliary_head(temporal).flatten(), observed


@torch.inference_mode()
def score(model, data, indices, table=None, diagnostics=False):
    model.eval()
    values = []
    activity = 0.
    for batch in indices.split(8):
        pos = None if table is None else table[batch].to(device="cuda", dtype=torch.long)
        output, observed = logits(model, data[batch].cuda(), pos, diagnostics=diagnostics)
        values.append(output.cpu().numpy())
        if diagnostics:
            activity += float(observed["input_rate"].mean(dim=1).sum())
    out = np.concatenate(values)
    require(np.isfinite(out).all(), "Nonfinite logits")
    return out, activity / len(indices) if diagnostics else None


def digest_training(model, optimizer, lr):
    states = [{name: tensor_sha(value) for name, value in state.items()}
              for state in optimizer.state.values()]
    return dict(model=digest_state(model), optimizer=states, scheduler=lr.state_dict(),
                cpu_rng=tensor_sha(torch.get_rng_state()),
                cuda_rng=[tensor_sha(value) for value in torch.cuda.get_rng_state_all()])


def restore(path, identity, model, optimizer, scheduler, batches, lrs):
    state = torch.load(path, map_location="cpu", weights_only=True)
    step = state["step"]
    require(state["identity"] == identity and 0 < step <= len(batches)
            and state["visits"] == sum(map(len, batches[:step]))
            and state["next_batch"] == (tensor_sha(batches[step]) if step < len(batches) else None)
            and (step == len(batches) or state["optimizer"]["param_groups"][0]["lr"] == lrs[step]),
            "Checkpoint identity, next batch, learning rate, or visits")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    for key in ("model", "optimizer", "cpu_rng", "cuda_rng", "scheduler"):
        del state[key]
    return state


def cutoffs(calibration):
    require(len(calibration) == 400, "Calibration size")
    return [float(np.sort(calibration)[-rank]) for rank in (21, 5)]


def original_replay(model, arm, data, cal, dev, old, tolerance):
    model.eval()
    actual = [original_score(arm, model, data, ix)[0].numpy() for ix in (cal, dev)]
    error = max(float(np.abs(actual[0] - old["calibration"]).max()),
                float(np.abs(actual[1] - old["original"]).max()))
    cuts = cutoffs(old["calibration"])
    flips = [int(np.count_nonzero((actual[1] > threshold) != (old["original"] > threshold)))
             for threshold in cuts]
    ref_cal_flips = [int(np.count_nonzero((actual[0] > threshold) != (old["calibration"] > threshold)))
                     for threshold in cuts]
    require(error <= tolerance and flips == ref_cal_flips == [0, 0] and cutoffs(actual[0]) == cuts,
            f"B4 D replay failed: max score delta {error}, dev flips {flips}, cal flips {ref_cal_flips}")
    return dict(max_abs_delta=error, dev_flips=flips, cal_flips=ref_cal_flips, cutoffs=cuts)


def run(root, mode, seed, direction, arm):
    started = perf_counter()
    config, protocol, reference, _, cfg, recipe, snapshot = load_contract(root)
    require(seed in protocol["seeds"] and direction in DIRECTIONS and arm in protocol["arms"] and
            mode in ("pilot", "aligned", "sham"), "Unregistered cell")
    if mode == "pilot":
        require(seed == protocol["seeds"][0], "Pilot is limited to seed 101")
    if mode == "sham":
        require(read_json(root / "aligned-analysis.json")["screen"]["aligned_pass"],
                "Sham endpoints require aligned passing the common screen")
    require(torch.__version__ == "2.8.0+cu128", "B4 training runtime changed")
    frozen, indices, layouts, _ = inputs(B4, cfg)
    data, rows = frozen["residual"], frozen["rows"]
    batches, _, lrs, plan = schedule(cfg, recipe, rows, seed, direction)
    directory = root / "models" / f"{seed}-{direction}-{arm}-{mode}"
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{seed}-{direction}-{arm}-D"
    expected = reference["endpoints"][name]
    shared = B4 / "models" / name
    require(plan["order_sha256"] == expected["order"] and plan["lr_sha256"] == expected["lr"],
            "B4 update schedule hashes")
    for path, key in (("complete.json", "receipt_sha256"), ("latest.pt", "checkpoint_sha256"),
                      ("scores.npz", "scores_sha256")):
        require(sha(shared / path) == expected[key], f"B4 D endpoint seal {name}/{path}")
    require(read_json(root / "train/complete.json")["passes_coverage"], "Training coverage gate")
    table, fields_sha = method_table(root, "train", "aligned" if mode == "pilot" else mode, len(data), snapshot)
    fit = torch.unique(torch.cat(batches))
    require(len(fit) == 798 and bool((table[fit] < CELLS).all()), "Training position/feature row mismatch")
    identity = dict(commit=snapshot["commit"], config_sha256=snapshot["config_sha256"], seed=seed, arm=arm,
                    direction=direction, method=mode, order=expected["order"], lr=expected["lr"],
                    backbone="B4 D O", backend=cfg["backends"][arm], train_fields_sha256=fields_sha)
    if mode != "pilot":
        evaluation, evaluation_sha = method_table(root, "evaluation", mode, len(data), snapshot)
        identity["evaluation_fields_sha256"] = evaluation_sha
    finish = directory / "complete.json"
    progress = directory / "latest.pt"
    scores_file = directory / "scores.npz"
    if finish.exists():
        saved = read_json(finish)
        require(saved["identity"] == identity, "Finished cell identity")
        if mode != "pilot":
            require(sha(progress) == saved["checkpoint_sha256"] and sha(scores_file) == saved["scores_sha256"],
                    "Completed cell checkpoint or scores changed")
        return

    prepared = perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    with patch("train_temporal.Detector", TransportDetector):
        model = new_model(cfg, recipe, frozen, seed, arm)
    initial = digest_state(model)
    require(initial == expected["initial_sha256"], "B4 D initial state")
    old = torch.load(shared / "latest.pt", map_location="cpu", weights_only=True)
    require(old["step"] == 612 and old["visits"] == 38560 and old["initial"] == initial,
            "B4 checkpoint training identity")
    with np.load(shared / "scores.npz", allow_pickle=False) as scores:
        archived = {name: scores[name] for name in ("calibration", "original", "cal_indices", "dev_indices")}
    if mode == "pilot":
        model.load_state_dict(old["model"], strict=True)
        sham, _ = method_table(root, "train", "sham", len(data), snapshot)
        fixed, fixed_activity = score(model, data, fit, diagnostics=True)
        same = torch.from_numpy(np.broadcast_to(IDENTITY, table.shape).copy())
        identity_values, _ = score(model, data, fit, same)
        require(np.array_equal(fixed, identity_values), "Identity gather changed original model logits")
        diagnostics = {}
        mask = (table[fit] != torch.from_numpy(IDENTITY)).numpy()
        for method, field in (("aligned", table), ("sham", sham)):
            test, activity = score(model, data, fit, field, diagnostics=True)
            cut = cutoffs(archived["calibration"])
            d = test - fixed
            diagnostics[method] = dict(changed_cells=int(np.count_nonzero((field[fit] !=
                (table[fit] if method == "sham" else torch.from_numpy(IDENTITY))).numpy())),
                moved_cells=int(mask.sum()), changed_logits=int(np.count_nonzero(d)),
                max_logit_delta=float(np.abs(d).max()), input_activity=activity,
                flips=[int(np.count_nonzero((test > value) != (fixed > value))) for value in cut])
            require(diagnostics[method]["changed_cells"] > 0 and diagnostics[method]["changed_logits"] > 0,
                    f"{method} field did not reach the first B4 blocks and head")
        report(finish, dict(identity=identity, clips=len(fit), identity_max_abs_delta=0,
                            fixed_input_activity=fixed_activity, diagnostic=diagnostics,
                            source_io_seconds=prepared, service_seconds=perf_counter() - started,
                            peak_bytes=torch.cuda.max_memory_allocated()))
        return

    cal, dev = torch.as_tensor(indices["calibration"]), torch.as_tensor(np.sort(layouts["993"].ravel()))
    require(np.array_equal(cal, archived["cal_indices"]) and np.array_equal(dev, archived["dev_indices"]),
            "B4 D score row order")
    require(bool((evaluation[torch.cat((cal, dev))] < CELLS).all()), "Incomplete evaluation positions")
    if mode == "aligned":
        replay_path = directory / "baseline-replay.json"
        if not replay_path.exists():
            model.load_state_dict(old["model"], strict=True)
            replay = original_replay(model, arm, data, cal, dev, archived, config["b4_replay_tolerance"])
            report(replay_path, dict(identity=identity, b4_checkpoint_sha256=expected["checkpoint_sha256"], **replay))
            with patch("train_temporal.Detector", TransportDetector):
                model = new_model(cfg, recipe, frozen, seed, arm)
        replay_seal = read_json(replay_path)
        require(replay_seal["identity"] == identity and replay_seal["dev_flips"] == [0, 0], "B4 D replay receipt")
    del old
    require(digest_state(model) == initial, "Model did not start from the paired random initialization")
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe["epochs"])
    step = visits = 0
    series = []
    compute = input_io = checkpoint_io = 0.
    roundtrip = False
    resumed = progress.exists()
    if resumed:
        state = restore(progress, identity, model, optimizer, scheduler, batches, lrs)
        require(state["initial"] == initial, "Restored initial-state provenance")
        step, visits, series = state["step"], state["visits"], state["series"]
        compute, input_io, checkpoint_io, roundtrip = (state[k] for k in
                                                       ("compute", "input_io", "checkpoint_io", "roundtrip"))
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    model.train()
    section, section_io = perf_counter(), input_io
    for step in range(step + 1, protocol["updates"] + 1):
        require(optimizer.param_groups[0]["lr"] == lrs[step - 1], "B4 learning-rate drift")
        batch = batches[step - 1]
        optimizer.zero_grad(set_to_none=True)
        io = perf_counter()
        clips, positions, y = data[batch], table[batch], labels[batch]
        input_io += perf_counter() - io
        losses = []
        micro = cfg["micro_batch"]
        for x, pos, target in zip(clips.split(micro), positions.split(micro), y.split(micro), strict=True):
            pred, _ = logits(model, x.cuda(), pos.to(device="cuda", dtype=torch.long), rates=True)
            loss = F.binary_cross_entropy_with_logits(pred, target.cuda(), reduction="sum") / len(batch)
            loss.backward()
            losses.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        visits += len(batch)
        if step in plan["lr_boundaries"]:
            scheduler.step()
        boundary = step == config["model_roundtrip_step"]
        if not (boundary or step % config["checkpoint_every"] == 0 or step == protocol["updates"]):
            continue
        loss = float(torch.stack(losses).sum())
        require(np.isfinite(loss), "Nonfinite loss")
        torch.cuda.synchronize()
        compute += perf_counter() - section - (input_io - section_io)
        series.append([step, visits, loss])
        timer = perf_counter()
        state = dict(identity=identity, initial=initial, step=step, visits=visits, series=series,
                     compute=compute, input_io=input_io, checkpoint_io=checkpoint_io, roundtrip=roundtrip,
                     next_batch=tensor_sha(batches[step]) if step < len(batches) else None,
                     model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        if boundary:
            before = digest_training(model, optimizer, scheduler)
            scratch = directory / "roundtrip.pt"
            atomic(scratch, lambda out: torch.save(state, out))
            restore(scratch, identity, model, optimizer, scheduler, batches, lrs)
            require(digest_training(model, optimizer, scheduler) == before, "Checkpoint roundtrip differed")
            roundtrip = True
            state["roundtrip"] = True
        atomic(progress, lambda out: torch.save(state, out))
        if boundary:
            scratch.unlink(missing_ok=True)
        checkpoint_io += perf_counter() - timer
        print(identity["method"], seed, direction, arm, step, visits, loss, flush=True)
        section, section_io = perf_counter(), input_io
    require(step == protocol["updates"] and visits == protocol["visits"] and roundtrip,
            "Endpoint update, visit or checkpoint test incomplete")
    scoring = perf_counter()
    cal_y, _ = score(model, data, cal, evaluation)
    dev_y, _ = score(model, data, dev, evaluation)
    restore(progress, identity, model, optimizer, scheduler, batches, lrs)
    cal_replay, _ = score(model, data, cal, evaluation)
    dev_replay, _ = score(model, data, dev, evaluation)
    require(np.array_equal(cal_replay, cal_y) and np.array_equal(dev_replay, dev_y),
            "Checkpoint scoring replay changed")
    atomic(scores_file, lambda out: np.savez_compressed(out, cal_indices=cal.numpy(), dev_indices=dev.numpy(),
                                                        calibration=cal_y, original=dev_y))
    report(finish, dict(identity=identity, initial_sha256=initial, steps=step, visits=visits,
                        roundtrip=roundtrip, resumed=resumed, training_curve=series,
                        prediction_max_abs_delta=0, threshold_changes=0, cutoffs=cutoffs(cal_y),
                        checkpoint_sha256=sha(progress), scores_sha256=sha(scores_file), compute_seconds=compute,
                        source_io_seconds=prepared, input_io_seconds=input_io, checkpoint_io_seconds=checkpoint_io,
                        evaluation_seconds=perf_counter() - scoring, service_seconds=perf_counter() - started,
                        throughput=visits / (compute + input_io), peak_bytes=torch.cuda.max_memory_allocated(),
                        free_bytes=shutil.disk_usage(root).free))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
