"""Verify streamed official ZIP member files and produce a resumable remainder."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path


def file_digests(path):
    crc = 0
    size = 0
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            crc = zlib.crc32(chunk, crc)
            sha.update(chunk)
    return size, crc, sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("remote_root", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("remaining_manifest", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists() or args.remaining_manifest.exists():
        raise FileExistsError("refusing to overwrite transfer verification outputs")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    verified = []
    remaining = []
    failures = []
    for index, row in enumerate(rows, 1):
        path = args.remote_root / "originals" / row["archive_role"] / row["official_member"]
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            size, crc, sha256 = file_digests(path)
            if size != row["member_size"]:
                raise ValueError(f"size mismatch {size} != {row['member_size']}")
            if f"{crc:08x}" != row["member_crc32"]:
                raise ValueError("official ZIP CRC32 mismatch")
            verified.append(dict(sample_id=row["sample_id"], path=str(path),
                                 source_video_id=row["source_video_id"],
                                 archive_role=row["archive_role"], bytes=size, sha256=sha256))
        except (OSError, ValueError) as error:
            remaining.append(row)
            failures.append(dict(sample_id=row["sample_id"], reason=str(error)))
        if index % 500 == 0 or index == len(rows):
            print(f"verified {index}/{len(rows)}, passed={len(verified)}, remaining={len(remaining)}",
                  flush=True)
    args.remaining_manifest.write_text("".join(json.dumps(row) + "\n" for row in remaining))
    ordered_digest = hashlib.sha256()
    for row in verified:
        ordered_digest.update(row["sample_id"].encode())
        ordered_digest.update(bytes.fromhex(row["sha256"]))
    result = dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  expected_files=len(rows), verified_files=len(verified),
                  remaining_files=len(remaining), verified_ordered_sample_and_sha256=ordered_digest.hexdigest(),
                  verified_bytes=sum(row["bytes"] for row in verified),
                  remaining_manifest_sha256=hashlib.sha256(args.remaining_manifest.read_bytes()).hexdigest(),
                  verified_media=verified,
                  failure_reasons=dict(__import__("collections").Counter(
                      item["reason"] for item in failures)),
                  first_failures=failures[:20])
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if failures and not args.allow_incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
