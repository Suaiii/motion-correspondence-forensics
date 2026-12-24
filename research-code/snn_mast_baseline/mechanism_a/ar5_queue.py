"""Detached, resumable A-R5 supervisor with a public lock per GPU worker."""

import fcntl
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter, time

from ar5_inputs import B4, EDITOR, ROUND, load_contract, report, require, sha
from readout import read_json


def worker(root, label, script, args, helper=None, extractor=False):
    command = [sys.executable, "-B", "-u", str(Path(__file__).with_name(script)), str(root), *map(str, args)]
    if helper is not None:
        command = [sys.executable, "-B", helper, "gpu-exec", "--", *command]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               AR5_EXTRACTOR="1" if extractor else "0")
    logs = root / "logs"
    log_path = logs / f"{label}.log"
    invocations = logs / f"{label}.json"
    history = read_json(invocations)["invocations"] if invocations.exists() else []
    start = perf_counter()
    with log_path.open("ab") as log:
        log.write(b"\n--- invocation ---\n")
        log.flush()
        offset = log.tell()
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        report(root / "stage.json", dict(label=label, worker_pid=proc.pid, supervisor_pid=os.getpid(),
                                         started_unix=time(), command=command))
        status = proc.wait()
    with log_path.open("rb") as log:
        log.seek(offset)
        match = re.search(rb"GPU acquired (\S+) wait_s ([\d.]+)", log.read())
    receipt = dict(exit_code=status, wall_seconds=perf_counter() - start, command=command,
                   gpu_uuid=match[1].decode() if match else None,
                   gpu_wait_seconds=float(match[2]) if match else None)
    report(invocations, dict(invocations=[*history, receipt]))
    require(status == 0 and bool(match) == (helper is not None), f"{label} failed. See {log_path}")


def verify_reference(root, shared, cfg):
    archive = read_json(Path(shared["b4_archive"]))
    checked = 0
    for line in (B4 / "dependencies.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = Path(name.lstrip("*"))
        require(path.is_file() and sha(path) == expected, f"Frozen B4 dependency differs: {path}")
        checked += 1
    baseline = EDITOR / ROUND / "check_cloud.py"
    key = subprocess.check_output([sys.executable, "-B", baseline], text=True)
    result = json.loads(key)
    require(result["fixed_rate_matches"] == 72 and result["endpoint_files"] == 36,
            "B4 D score receipt validation")
    report(root / "reference.json", dict(**result, b4_snapshot=archive["training_commit"],
                                         dependency_files=checked, helper_sha256=cfg["helper_sha256"]))


def main(root):
    _, protocol, _, shared, cfg, _recipe, snapshot = load_contract(root)
    helper = shared["helper"]
    require(sha(Path(helper)) == shared["helper_sha256"] == cfg["helper_sha256"], "Public GPU helper hash")
    (root / "logs").mkdir(exist_ok=True)
    if not (root / "reference.json").is_file():
        verify_reference(root, shared, cfg)

    def cpu_phase(name):
        if not (root / name / "complete.json").exists():
            worker(root, f"prepare-{name}", "ar5_inputs.py", [name], extractor=True)
        return read_json(root / name / "complete.json")

    def cell(mode, seed, direction, arm):
        label = f"{seed}-{direction}-{arm}-{mode}"
        artifact = root / "models" / label / "complete.json"
        if not artifact.exists():
            worker(root, label, "ar5_train.py", [mode, seed, direction, arm], helper)
        receipt = read_json(artifact)
        require(receipt["identity"]["commit"] == snapshot["commit"], f"A-R5 cell seal {label}")
        return dict(seal_sha256=sha(artifact), receipt=receipt)

    train = cpu_phase("train")
    if not train["passes_coverage"]:
        return dict(status="stopped_training_coverage", aligned=0, sham=0)
    seed101 = protocol["seeds"][0]
    matrix = tuple(product(protocol["train_sources"], protocol["arms"]))
    pilots = {f"{d}-{a}": cell("pilot", seed101, d, a) for d, a in matrix}
    report(root / "pilot-admission.json", pilots)
    cpu_phase("evaluation")
    done = {}
    for seed in protocol["seeds"]:
        for direction, arm in matrix:
            done[f"{seed}-{direction}-{arm}"] = cell("aligned", seed, direction, arm)
        if seed == seed101:
            require(all(item["receipt"]["roundtrip"] and item["receipt"]["threshold_changes"] == 0
                        for item in done.values()), "Seed 101 score or resume gate")
            service = sum(item["receipt"]["service_seconds"] for item in done.values())
            report(root / "first-block.json", dict(endpoints=done, remaining_service_seconds=service * 2))
    require(len(done) == 12, "Incomplete aligned matrix")
    aligned = root / "aligned-analysis.json"
    if not aligned.exists():
        worker(root, "aligned-analysis", "ar5_stats.py", ["aligned"])
    worker(root, "aligned-audit", "ar5_audit.py", ["aligned"])
    if not read_json(aligned)["screen"]["aligned_pass"]:
        return dict(status="stopped_common_screen", aligned=12, sham=0)
    for seed, (direction, arm) in product(protocol["seeds"], matrix):
        cell("sham", seed, direction, arm)
    worker(root, "sham-analysis", "ar5_stats.py", ["sham"])
    worker(root, "sham-audit", "ar5_audit.py", ["sham"])
    return dict(status="complete_control_screen", aligned=12, sham=12)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            outcome = main(root)
        except Exception as error:
            report(root / "queue-exit.json", dict(exit_code=1, error=repr(error), ended_unix=time()))
            raise
        report(root / "queue-exit.json", dict(exit_code=0, **outcome, ended_unix=time()))
