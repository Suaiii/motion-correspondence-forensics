"""Download the pinned validation ZIP and verify every published media member."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import PurePosixPath
import shutil
import zipfile

from acquire import MIN_FREE, ROOT, VAL, VAL_SIZE, VIDEO, read_range, save

BLOCK_SIZE = 32 * 1024**2
ARCHIVE_SHA256 = "aba02ecd57528257249dd38b72b7a34c9d56bc75d4f2541a721b2778f1d864a6"


def download(path):
    if path.exists():
        if path.stat().st_size != VAL_SIZE:
            raise ValueError("validation ZIP size mismatch")
        return
    partial = path.with_suffix(".zip.part")
    chunks = path.with_suffix(".zip.blocks")
    chunks.mkdir(exist_ok=True)
    offsets = range(0, VAL_SIZE, BLOCK_SIZE)
    pending = [offset for offset in offsets if not (chunks / str(offset)).exists()]
    if not partial.exists() and len(pending) != len(offsets):
        raise ValueError("partial ZIP is missing but completed blocks exist")
    fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o644)

    def fetch(offset):
        count = min(BLOCK_SIZE, VAL_SIZE - offset)
        if shutil.disk_usage(ROOT).free - count < MIN_FREE:
            raise OSError("data disk reached its reserve")
        try:
            payload = read_range(VAL, VAL_SIZE, offset, count)
        except (OSError, IncompleteRead):
            step = 8 * 1024**2
            payload = b"".join(read_range(VAL, VAL_SIZE, start, min(step, offset + count - start))
                               for start in range(offset, offset + count, step))
        if os.pwrite(fd, payload, offset) != count:
            raise OSError("short ZIP write")
        (chunks / str(offset)).touch()

    try:
        for _ in range(3):
            done = len(offsets) - len(pending)
            failed = []
            with ThreadPoolExecutor(max_workers=8) as pool:
                jobs = {pool.submit(fetch, offset): offset for offset in pending}
                for job in as_completed(jobs):
                    try:
                        job.result()
                    except (OSError, IncompleteRead) as exc:
                        failed.append(jobs[job])
                        print(f"validation block {jobs[job]} deferred: {exc}", flush=True)
                    else:
                        done += 1
                        if done % 25 == 0 or done == len(offsets):
                            print(f"validation archive blocks {done}/{len(offsets)}", flush=True)
            pending = failed
            if not pending:
                break
        if pending:
            raise OSError(f"{len(pending)} validation blocks still incomplete")
        os.fsync(fd)
    finally:
        os.close(fd)
    if partial.stat().st_size != VAL_SIZE:
        raise ValueError("partial ZIP size mismatch")
    partial.replace(path)


def extract(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("validation ZIP SHA-256 differs from ModelScope metadata")
    counts, published = Counter(), Counter()
    receipts = ROOT / "receipts"
    partial = receipts / "val_full.jsonl.part"
    with zipfile.ZipFile(path) as archive, partial.open("w") as output:
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if not name.parts or name.parts[0] != "GenVideo-Val":
                continue
            if name.suffix.lower() not in VIDEO | {".gif"}:
                continue
            if len(name.parts) == 3 and name.parts[1] == "Real":
                group = "msrvtt"
            elif len(name.parts) == 4 and name.parts[1] == "Fake":
                group = name.parts[2]
            else:
                raise ValueError(f"unexpected media member: {member.filename}")
            published[group] += 1
            payload = archive.read(member)
            row = save(ROOT, group, member.filename, payload, VAL, f"genvideo-val:{group}:{name.stem}")
            output.write(json.dumps(row) + "\n")
            counts[group] += 1
            if sum(counts.values()) % 1000 == 0:
                print(f"validation members verified {sum(counts.values())}", flush=True)
    if published != counts or len(counts) != 11:
        raise ValueError("incomplete GenVideo validation coverage")
    partial.replace(receipts / "val_full.jsonl")
    receipt = dict(archive_url=VAL, archive_size=VAL_SIZE, archive_sha256=digest,
                   verified_media=sum(counts.values()), counts=dict(counts))
    (receipts / "val_full_complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    archive_path = ROOT / "upstream" / "GenVideo-Val.zip"
    download(archive_path)
    extract(archive_path)
