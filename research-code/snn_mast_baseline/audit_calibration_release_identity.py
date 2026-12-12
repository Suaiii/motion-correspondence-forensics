"""Link calibration candidate receipts to exact upstream test clips."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from hashlib import file_digest


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def audit(candidate_path, receipt_path, split_path, links_path):
    candidates = lines(candidate_path)
    released = Counter(row["Video_id"] for row in lines(split_path))
    release_hash = digest(split_path)
    index = {}
    for row in lines(receipt_path):
        if row["label"] != "real":
            continue
        key = (row["source_video_id_candidate"], row["sha256"])
        if key in index:
            raise ValueError("duplicate real receipt identity")
        index[key] = row

    links, counts = [], Counter()
    member_pattern = re.compile(r"([A-Za-z0-9_-]{11})_(\d+)_(\d+)to(\d+)\.mp4")
    for candidate in candidates:
        row = index[candidate["source_id"], candidate["sha256"]]
        member = Path(row["member"]).name
        parsed = member_pattern.fullmatch(member)
        if (parsed is None or parsed[1] != candidate["source_id"]
                or int(parsed[4]) <= int(parsed[3]) or released[member] != 1
                or row["official_split"] != "test" or row["official_test_metadata_sha256"] != release_hash
                or row["path"] != candidate["path"] or not row["zip_member_crc_verified"]):
            raise ValueError(f"inconsistent archive and release linkage: {member}")
        counts[row["ancestor_status"]] += 1
        links.append(dict(source_id=candidate["source_id"], release_clip=member, sha256=candidate["sha256"]))
    if len({row["release_clip"] for row in links}) != len(candidates):
        raise ValueError("candidate release clip names are not distinct")
    with links_path.open("x") as stream:
        for link in links:
            print(json.dumps(link), file=stream)
    print(json.dumps(dict(
        candidates=len(candidates), exact_unique_test_clip_links=len(links),
        ancestor_status=dict(counts), zip_member_crc_verified=len(links),
        upstream_test_sha256=release_hash, candidate_sha256=digest(candidate_path),
        archive_receipt_sha256=digest(receipt_path),
        clip_links_sha256=digest(links_path),
    ), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "receipt", "upstream_test", "links_output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.candidates, args.receipt, args.upstream_test, args.links_output)
