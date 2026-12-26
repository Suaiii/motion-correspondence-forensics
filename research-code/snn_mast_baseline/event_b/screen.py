"""Blind, fail-closed all-pairs duplicate-component admission for event coding."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys

from base import CFG, DATA, COMMIT, check, digest, emit, lines, manifest, pilots, put, read, room, sha, source
from confirmed_pairs import review


def screen():
    check((DATA / "survey/pilot.ready.json").is_file(), "pilot missing")
    check((DATA / "survey/full.ready.json").is_file(), "full survey incomplete")
    pilot_ready = read(DATA / "survey/pilot.ready.json")
    full_ready = read(DATA / "survey/full.ready.json")
    for name, receipt in (("pilot", pilot_ready), ("full", full_ready)):
        report = DATA / f"survey/{name}.jsonl"
        check(sha(report) == receipt["sha256"], f"{name} report hash")
        binding = receipt["binding"]
        check(binding["manifest"] == sha(Path("/root/autodl-tmp/cvpr27/runs/r016_training_20261201/n3/manifest.jsonl")),
              f"{name} manifest receipt")
        check(binding["config"] == sha(Path(__file__).with_name("config.json")), f"{name} config receipt")
        check(binding["base"] == sha(Path(__file__).with_name("base.py")), f"{name} base receipt")
        check(binding["script"] == sha(Path(__file__).with_name("survey.py")), f"{name} survey receipt")
    docs = manifest()
    pilot_rows = lines(DATA / "survey/pilot.jsonl")
    full_rows = lines(DATA / "survey/full.jsonl")
    combined = sorted(pilot_rows + full_rows, key=lambda row: row["n3_index"])
    check(len(combined) == len(docs) == 28044, "survey denominator")
    check([row["n3_index"] for row in combined] == [row["n3_index"] for row in docs], "survey source order")
    check(all(row["sample_id"] == doc["sample_id"] and
              row["expected_sha256"] == doc["expected_sha256"]
              for row, doc in zip(combined, docs, strict=True)), "survey identities")
    by_id = {doc["sample_id"]: doc for doc in docs}
    accepted = [row for row in combined if not row["reject"]]
    check(all(len(row["rgb_sha256"]) == 8 and len(row["phash"]) == 5 and
              len(row["phash_indices"]) == 5 and all(len(slot) == 2 for slot in row["phash"])
              for row in accepted),
          "fingerprint shape")

    # The C++ index sees only opaque row numbers, RGB hashes and pHashes.
    # Labels, sources, paths, and split assignments are not written to its input.
    input_path = DATA / "survey/phash-input.txt"
    parents_path = DATA / "survey/phash-parents.txt"
    with input_path.open("w") as stream:
        stream.write(f"{len(accepted)}\n")
        for row in accepted:
            stream.write(" ".join(value for slot in row["phash"] for value in slot) + "\n")
        for row in accepted:
            stream.write(" ".join(row["rgb_sha256"]) + "\n")
    source_cpp = Path(__file__).with_name("phash_screen.cpp")
    binary = DATA / "survey/phash-screen"
    subprocess.run(["g++", "-O3", "-std=c++17", "-o", str(binary), str(source_cpp)], check=True)
    completed = subprocess.run([str(binary), str(input_path), str(parents_path)],
                               text=True, capture_output=True, check=False)
    print(completed.stderr, flush=True)
    check(completed.returncode == 0, f"phash screening failed ({completed.returncode})")
    roots = [int(value) for value in parents_path.read_text().splitlines()[1:]]
    check(len(roots) == len(accepted), "component row count")
    groups = defaultdict(list)
    for row, root in zip(accepted, roots, strict=True):
        groups[root].append(row["sample_id"])
    components = []
    excluded_ids = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        members = sorted(members)
        group_id = sha256(("evt1:component:" + "\n".join(members)).encode()).hexdigest()
        components.append(dict(component_id=group_id, sample_ids=members, n=len(members)))
        excluded_ids.update(members)
    components.sort(key=lambda item: item["component_id"])
    component_for = {sample_id: item["component_id"] for item in components for sample_id in item["sample_ids"]}
    representatives, pair_review = review(components, by_id, accepted)
    excluded_ids.difference_update(representatives)

    # Assign all pools after content-only grouping has finished. Each eligible
    # ancestor appears once; train/calibration/development are deterministic.
    eligible = [row for row in accepted if row["sample_id"] not in excluded_ids]
    pools = defaultdict(list)
    for row in eligible:
        pools[source(by_id[row["sample_id"]])].append(by_id[row["sample_id"]])
    assignments = {}
    quotas = CFG["split"]
    check(quotas=={"kinetics400":[6000,1000,2000], "pika":[6000,0,1000]}, "split contract")
    for name, quota in quotas.items():
        rows = sorted(pools[name], key=lambda row: digest(CFG["prefix"] + row["ancestor_id"]))
        check(len(rows) >= sum(quota), f"STOP_SHORTAGE {name}: {len(rows)} < {sum(quota)}")
        train_n, cal_n, dev_n = quota
        for row in rows[:train_n]:
            assignments[row["sample_id"]] = "train"
        for row in rows[train_n:train_n + cal_n]:
            assignments[row["sample_id"]] = "calibration"
        for row in rows[train_n + cal_n:train_n + cal_n + dev_n]:
            assignments[row["sample_id"]] = "development_test"
    unseen = set(("Crafter", "Gen2", "HotShot", "Lavie", "ModelScope", "MoonValley",
                  "MorphStudio", "Show_1", "Sora", "WildScrape"))
    for name in unseen:
        check(len(pools[name]) > 0, f"STOP_MISSING_SOURCE {name}")
        for row in pools[name]:
            assignments[row["sample_id"]] = "development_test"
    check(Counter(assignments.values())["train"] == 12000, "train row count")
    check(Counter(assignments.values())["calibration"] == 1000, "calibration row count")
    expected_dev = 3000 + sum(len(pools[name]) for name in unseen)
    check(Counter(assignments.values())["development_test"] == expected_dev, "development row count")
    for name, quota in quotas.items():
        check([sum(source(by_id[sid])==name and role==split for sid,role in assignments.items())
               for split in ("train","calibration","development_test")] == quota, f"{name} split counts")

    material = []
    for record in combined:
        doc = by_id[record["sample_id"]]
        row = dict(sample_id=doc["sample_id"], ancestor_id=doc["ancestor_id"],
                   label=doc["label"], split=assignments.get(doc["sample_id"], "not_selected"),
                   generator=doc["generator"], real_source=doc["real_source"],
                   expected_sha256=doc["expected_sha256"], path=doc["path"],
                   n3_index=doc["n3_index"], native_pts=record.get("pts", []),
                   ordinals=record.get("ordinals", []), rgb_sha256=record.get("rgb_sha256", []),
                   reject=record["reject"],
                   component_id=component_for.get(doc["sample_id"], ""),
                   component_representative=doc["sample_id"] in representatives,
                   content_excluded=doc["sample_id"] in excluded_ids)
        material.append(row)
    emit(DATA / "survey/components.jsonl", [
        dict(component_id=item["component_id"], sample_id=sample_id)
        for item in components for sample_id in item["sample_ids"]
    ])
    emit(DATA / "cohort.jsonl", [row for row in material if row["split"] != "not_selected"])
    emit(DATA / "survey/admission.jsonl", material)

    counts = Counter()
    rejects = Counter()
    selected_by_source = defaultdict(Counter)
    for record in combined:
        doc = by_id[record["sample_id"]]
        name = source(doc)
        if record["reject"]:
            rejects[f"{name}:{record['reject']}"] += 1
        else:
            counts[name] += 1
            selected_by_source[name][assignments.get(record["sample_id"], "not_selected")] += 1
    summary = dict(
        status="screen_complete",
        commit=COMMIT,
        manifest_sha256=sha(Path("/root/autodl-tmp/cvpr27/runs/r016_training_20261201/n3/manifest.jsonl")),
        survey_sha256={"pilot": pilot_ready["sha256"], "full": full_ready["sha256"]},
        cpp_sha256=sha(source_cpp),
        input_sha256=sha(input_path),
        components_sha256=sha(DATA / "survey/components.jsonl"),
        cohort_sha256=sha(DATA / "cohort.jsonl"),
        admission_sha256=sha(DATA / "survey/admission.jsonl"),
        accepted=len(accepted),
        rendition_review=pair_review,
        representative_rule="screen-r2: min sample_id of each confirmed rendition pair; quarantine all unresolved groups",
        review_sha256=sha(Path(__file__).with_name('confirmed_pairs.py')),
        unique_after_component_exclusion=len(eligible),
        component_count=len(components),
        excluded_endpoints=len(excluded_ids),
        accepted_by_source=dict(sorted(counts.items())),
        rejects=dict(sorted(rejects.items())),
        assignments={name: dict(sorted(values.items())) for name, values in sorted(selected_by_source.items())},
        train=Counter(assignments.values())["train"],
        calibration=Counter(assignments.values())["calibration"],
        development=Counter(assignments.values())["development_test"],
        selection="sha256(evt1:+ancestor_id), source-blind candidate grouping completed first",
    )
    put(DATA / "survey/admission.ready.json", summary)
    print(json.dumps(summary, sort_keys=True, indent=2), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] == ["screen"], "usage: screen.py screen")
    with open(DATA / "screen.lock", "a+b") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(len(COMMIT) == 40, "execution SHA required")
        room()
        check(not (DATA/'survey/admission.ready.json').exists(), 'admission already published')
        screen()
