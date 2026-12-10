"""Read selected official AIGVDBench ZIP central-directory metadata via ranges."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile


REVISION = "bf48acaa4920990af3dd2a511ea88e63354df305"
ARCHIVES = {
    "real": "AIGVDBench/Real/Real.zip",
    "HunyuanVideo": "AIGVDBench/OpenSource/T2V/HunyuanVideo.zip",
    "Wan2.1": "AIGVDBench/OpenSource/T2V/Wan2.1.zip",
}
BASE_URL = f"https://huggingface.co/datasets/AIGVDBench/AIGVDBench/resolve/{REVISION}"


class RangeReader:
    def __init__(self, url):
        self.url = url
        self.position = 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=45) as response:
            if response.status != 206:
                raise ValueError(f"server does not support byte ranges: {response.status}")
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
            if len(response.read()) != 1:
                raise ValueError("unexpected ZIP range probe length")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            self.position = offset
        elif whence == 1:
            self.position += offset
        elif whence == 2:
            self.position = self.size + offset
        else:
            raise ValueError(f"invalid seek mode: {whence}")
        return self.position

    def read(self, count=-1):
        if count is None or count < 0:
            count = self.size - self.position
        end = min(self.size, self.position + count)
        if end <= self.position:
            return b""
        start = self.position
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            expected = f"bytes {start}-{end - 1}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(f"unexpected ZIP range response: {response.status}")
            data = response.read()
        if len(data) != end - start:
            raise ValueError("short ZIP range response")
        self.position = end
        return data


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_split", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    names = {row["Video_id"] for row in (
        json.loads(line) for line in args.test_split.read_text().splitlines() if line.strip())}
    args.output_directory.mkdir(parents=True, exist_ok=True)
    split_hash = digest(args.test_split)
    receipts = {}
    for name, relative_path in ARCHIVES.items():
        url = f"{BASE_URL}/{relative_path}"
        with zipfile.ZipFile(RangeReader(url)) as archive:
            matched = []
            for member in archive.infolist():
                if member.is_dir():
                    continue
                filename = member.filename.removeprefix("videos/")
                if filename in names:
                    matched.append(dict(filename=filename, file_size=member.file_size,
                                        compress_size=member.compress_size, crc32=member.CRC,
                                        header_offset=member.header_offset,
                                        compression=member.compress_type))
            catalog = dict(archive=name, revision=REVISION, url=url,
                           archive_size=archive.fp.size, official_test_split_sha256=split_hash,
                           members=matched)
        target = args.output_directory / f"{name}.json"
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(catalog, separators=(",", ":")) + "\n")
        receipts[name] = dict(members=len(matched), catalog_sha256=digest(target),
                              archive_size=catalog["archive_size"])
        print(name, receipts[name], flush=True)
    receipt = dict(revision=REVISION, official_test_split_sha256=split_hash,
                  archives=receipts)
    target = args.output_directory / "receipt.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
