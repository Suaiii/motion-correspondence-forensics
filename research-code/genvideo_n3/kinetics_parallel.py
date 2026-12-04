"""Read bounded prefixes from distinct official Kinetics-400 training shards."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tarfile

from acquire import ROOT, extract_tar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=24)
    parser.add_argument("--per-shard", type=int, default=145)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--offset", type=int, default=1)
    args = parser.parse_args()
    urls = (ROOT / "upstream/k400_train_path.txt").read_text().split()
    random.Random(20261201).shuffle(urls)
    urls = urls[args.offset:args.offset + args.shards]
    if any(not url.startswith("https://s3.amazonaws.com/kinetics/400/train/part_") for url in urls):
        raise ValueError("unexpected CVDF URL")
    shards = ROOT / "receipts" / f"k400_prefix_{args.offset}"
    shards.mkdir(exist_ok=False)

    def acquire(url):
        name = Path(url).name.split(".")[0]
        ids = set()
        with (shards / f"{name}.jsonl").open("w", buffering=1) as handle:
            try:
                extract_tar(ROOT, url, "kinetics400", args.per_shard, handle, ids)
            except (OSError, ValueError, tarfile.TarError) as exc:
                return name, len(ids), f"{type(exc).__name__}: {exc}"
        return name, len(ids), None

    counts = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for job in as_completed([workers.submit(acquire, url) for url in urls]):
            name, size, error = job.result()
            print(name, size, error, flush=True)
            counts[name] = size
    (shards / "complete.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
