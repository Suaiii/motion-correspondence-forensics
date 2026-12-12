"""Stream selected official ZIP members directly into the remote project cloud."""

import argparse
import hashlib
import json
import shlex
import struct
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import requests
import zlib
from pathlib import Path


ZIP_HEADER = struct.Struct("<4s2B4HL2L2H")


class RangeClient:
    def __init__(self, url):
        self.base_url = url
        self.current_url = url
        self.size = None
        self._lock = threading.Lock()
        self._sessions = threading.local()

    def session(self):
        if not hasattr(self._sessions, "value"):
            self._sessions.value = requests.Session()
        return self._sessions.value

    def read(self, start, end):
        for attempt in range(6):
            with self._lock:
                current_url = self.current_url
            try:
                with self.session().get(
                        current_url, headers={"Range": f"bytes={start}-{end}"},
                        timeout=(20, 180), stream=False) as response:
                    expected = f"bytes {start}-{end}/{self.size}"
                    content_range = response.headers.get("Content-Range")
                    if response.status_code != 206 or content_range != expected:
                        status = response.status_code
                        if status == 403 or status == 429 or status >= 500:
                            with self._lock:
                                self.current_url = self.base_url
                            if attempt == 5:
                                response.raise_for_status()
                                raise ValueError(f"unexpected range response {status} {content_range}")
                            time.sleep(min(2 ** attempt, 12))
                            continue
                        raise ValueError(f"unexpected range response {response.status_code} {content_range}")
                    with self._lock:
                        if self.current_url == current_url:
                            self.current_url = response.url
                    payload = response.content
            except requests.HTTPError as error:
                status = error.response.status_code
                with self._lock:
                    if status == 403 or status >= 500 or status == 429:
                        self.current_url = self.base_url
                if status != 403 and status < 500 and status != 429:
                    raise
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 12))
                continue
            except (requests.ConnectionError, requests.Timeout):
                with self._lock:
                    self.current_url = self.base_url
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 12))
                continue
            if len(payload) != end - start + 1:
                raise ValueError("short ZIP range response")
            return payload
        raise RuntimeError("could not refresh the official ZIP download URL")

    def probe(self):
        with requests.Session() as session:
            response = session.get(self.base_url, headers={"Range": "bytes=0-0"},
                                   timeout=(20, 60), stream=False)
        with response:
            content_range = response.headers.get("Content-Range")
            if response.status_code != 206 or not content_range:
                raise ValueError("official ZIP endpoint does not support byte ranges")
            self.size = int(content_range.rsplit("/", 1)[1])
            self.current_url = response.url
            if len(response.content) != 1:
                raise ValueError("unexpected ZIP range probe length")


def unpack_member(client, row):
    header_offset = row["local_header_offset"]
    encoded_name = f"videos/{row['official_member']}".encode("ascii")
    first_range_end = header_offset + ZIP_HEADER.size + len(encoded_name) + 4096 + row["member_compressed_size"] - 1
    archive_chunk = client.read(header_offset, first_range_end)
    header = archive_chunk[:ZIP_HEADER.size]
    (signature, _, _, flags, method, _, _, crc32, compressed_size,
     file_size, filename_size, extra_size) = ZIP_HEADER.unpack(header)
    if signature != b"PK\x03\x04" or flags & 0x1:
        raise ValueError(f"invalid or encrypted ZIP local header: {row['official_member']}")
    if (method != row["compression"] or crc32 != int(row["member_crc32"], 16)
            or compressed_size != row["member_compressed_size"]
            or file_size != row["member_size"]):
        raise ValueError(f"ZIP header differs from the pinned central directory: {row['official_member']}")
    if filename_size != len(encoded_name):
        raise ValueError(f"unexpected local ZIP member name length: {row['official_member']}")
    header_tail_start = ZIP_HEADER.size
    header_tail = archive_chunk[header_tail_start:header_tail_start + filename_size + extra_size]
    filename = header_tail[:filename_size].decode("utf-8" if flags & 0x800 else "cp437")
    if filename.removeprefix("videos/") != row["official_member"]:
        raise ValueError(f"ZIP member name differs from official split: {filename}")
    compressed_start = header_offset + ZIP_HEADER.size + filename_size + extra_size
    compressed_end = compressed_start + compressed_size
    chunk_end = header_offset + len(archive_chunk)
    if compressed_end <= chunk_end:
        start = compressed_start - header_offset
        compressed = archive_chunk[start:start + compressed_size]
    else:
        compressed = client.read(compressed_start, compressed_end - 1)
    if method == 8:
        content = zlib.decompress(compressed, -zlib.MAX_WBITS)
    elif method == 0:
        content = compressed
    else:
        raise ValueError(f"unsupported ZIP compression method {method}")
    if len(content) != file_size or zlib.crc32(content) != crc32:
        raise ValueError(f"uncompressed ZIP integrity check failed: {row['official_member']}")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("remote_root")
    parser.add_argument("--ssh-target", required=True,
                        help="SSH user@host target, authenticated by the caller's SSH_ASKPASS environment")
    parser.add_argument("--ssh-port", type=int, required=True)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("manifest is empty")
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not Path(args.remote_root).is_absolute():
        parser.error("--remote-root must be an absolute path on the cloud instance")

    clients = {}
    for row in rows:
        key = row["archive_role"]
        if key not in clients:
            clients[key] = RangeClient(row["archive_url"])
            clients[key].probe()

    root = args.remote_root.rstrip("/")
    command = ["ssh", "-p", str(args.ssh_port), "-o", "ConnectTimeout=15",
               "-o", "PreferredAuthentications=password", "-o", "NumberOfPasswordPrompts=1",
               args.ssh_target,
               f"mkdir -p {shlex.quote(root)} && tar -x -f - -C {shlex.quote(root)}"]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE)
    total_bytes = 0
    file_digests = hashlib.sha256()
    executor = ThreadPoolExecutor(max_workers=args.workers)
    rows_iterator = iter(rows)
    pending = []
    for _ in range(min(args.workers, len(rows))):
        row = next(rows_iterator, None)
        if row is not None:
            pending.append((row, executor.submit(unpack_member, clients[row["archive_role"]], row)))
    try:
        with tarfile.open(fileobj=process.stdin, mode="w|") as stream:
            for index in range(1, len(rows) + 1):
                row, result = pending.pop(0)
                content = result.result()
                next_row = next(rows_iterator, None)
                if next_row is not None:
                    pending.append((next_row, executor.submit(
                        unpack_member, clients[next_row["archive_role"]], next_row)))
                relative = f"originals/{row['archive_role']}/{row['official_member']}"
                member = tarfile.TarInfo(relative)
                member.size = len(content)
                member.mode = 0o644
                member.mtime = 0
                stream.addfile(member, __import__("io").BytesIO(content))
                total_bytes += len(content)
                file_digests.update(row["sample_id"].encode())
                file_digests.update(hashlib.sha256(content).digest())
                if index % args.progress_every == 0 or index == len(rows):
                    print(f"streamed {index}/{len(rows)} files, {total_bytes / 1e9:.3f} GB",
                          flush=True)
        process.stdin.close()
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    stderr = process.stderr.read().decode(errors="replace")
    status = process.wait()
    if status:
        raise RuntimeError(f"remote tar extraction failed with exit {status}: {stderr[-2000:]}")
    print(json.dumps(dict(files=len(rows), uncompressed_bytes=total_bytes,
                          ordered_sample_and_content_digest=file_digests.hexdigest(),
                          remote_root=root), indent=2))


if __name__ == "__main__":
    main()
