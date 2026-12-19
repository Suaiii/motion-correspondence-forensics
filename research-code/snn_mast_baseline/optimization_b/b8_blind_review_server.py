"""Local-only blind review server for the B8 full-screen-03 queue."""

import argparse
from collections import Counter
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlparse

RUN = Path(
    "/root/autodl-tmp/cvpr27/runs/snn_ab_20261213_v1/"
    "opt_b/b8_screen_replay_v1/full-screen-03"
)
RESULTS = RUN / "results"
PUBLIC_CANDIDATES = RESULTS / "full-blind-review/blind-review.csv"
PUBLIC_NEGATIVES = RESULTS / "full-blind-review/negative-controls.csv"
CANDIDATE_ANSWER = RESULTS / "truth-private/full-review-answer-key.json"
NEGATIVE_ANSWER = RESULTS / "truth-private/negative-answer-key.json"
N3_SIGNATURES = RESULTS / "n3-signatures.jsonl"
CURRENT_SIGNATURES = RESULTS / "current-signatures.jsonl"
DECISIONS = RESULTS / "full-blind-review/manual-decisions.csv"
ALLOWED_DECISIONS = {"same_source", "different", "uncertain"}

_lock = threading.Lock()
_queue = []
_pair_sources = {}
_first_images = {}
_candidate_ids = set()
_decisions = {}
_motion_cache = {}


def _read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _load_answer_pairs(path):
    return json.loads(Path(path).read_text())["pairs"]


def _load_queue():
    global _queue, _pair_sources, _first_images, _candidate_ids, _decisions
    candidates = _read_csv(PUBLIC_CANDIDATES)
    negatives = _read_csv(PUBLIC_NEGATIVES)
    if len(candidates) != 347 or len(negatives) != 400:
        raise ValueError("B8 review queue denominator changed")
    if any(row.get("visual_decision") or row.get("reason")
           for row in candidates + negatives):
        raise ValueError("source review manifests must remain blank and immutable")

    candidate_answers = {
        row["pair_id"]: row for row in _load_answer_pairs(CANDIDATE_ANSWER)
    }
    negative_answers = {
        row["pair_id"]: row for row in _load_answer_pairs(NEGATIVE_ANSWER)
    }
    if len(candidate_answers) != 347 or len(negative_answers) != 400:
        raise ValueError("private answer-key denominator changed")

    n3_by_id = {
        row["sample_id"]: row["path"] for row in _read_jsonl(N3_SIGNATURES)
    }
    current_by_id = {
        row["sample_id"]: row["path"] for row in _read_jsonl(CURRENT_SIGNATURES)
    }
    queue = []
    pair_sources = {}
    first_images = {}
    candidate_ids = set()
    for row in candidates:
        pair_id = row["pair_id"]
        answer = candidate_answers.get(pair_id)
        if answer is None:
            raise ValueError(f"candidate answer key missing pair {pair_id}")
        queue.append({
            "pair_id": pair_id,
            "image_url": f"/image/{pair_id}",
            "decision": "",
            "reason": "",
        })
        first_images[pair_id] = row["contact_sheet"]
        pair_sources[pair_id] = (
            answer["query_path"],
            answer["current_path"],
        )
        candidate_ids.add(pair_id)
    for row in negatives:
        pair_id = row["pair_id"]
        answer = negative_answers.get(pair_id)
        if answer is None:
            raise ValueError(f"negative answer key missing pair {pair_id}")
        query_id, target_id = answer["query_id"], answer["target_id"]
        if query_id not in n3_by_id or target_id not in current_by_id:
            raise ValueError(f"negative signature path missing pair {pair_id}")
        queue.append({
            "pair_id": pair_id,
            "image_url": f"/image/{pair_id}",
            "decision": "",
            "reason": "",
        })
        first_images[pair_id] = row["contact_sheet"]
        pair_sources[pair_id] = (n3_by_id[query_id], current_by_id[target_id])

    answer_rows = {}
    if DECISIONS.exists():
        for row in _read_csv(DECISIONS):
            if row["pair_id"] not in {item["pair_id"] for item in queue}:
                raise ValueError("saved decision refers to an unknown pair")
            if row["visual_decision"] not in ALLOWED_DECISIONS:
                raise ValueError("saved decision label is invalid")
            answer_rows[row["pair_id"]] = row
    for row in queue:
        saved = answer_rows.get(row["pair_id"])
        if saved:
            row["decision"] = saved["visual_decision"]
            row["reason"] = saved["reason"]
    secrets.SystemRandom().shuffle(queue)
    _queue, _pair_sources, _first_images, _candidate_ids, _decisions = (
        queue, pair_sources, first_images, candidate_ids, answer_rows
    )


def _motion_strip(pair_id):
    with _lock:
        cached = _motion_cache.get(pair_id)
        if cached is not None:
            return cached
        paths = _pair_sources[pair_id]

    import av
    import numpy as np
    from PIL import Image, ImageDraw

    window_start, window_end = 1.0, 3.0
    decoded_rows = []
    for source_path in paths:
        frames, timestamps = [], []
        with av.open(source_path) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            origin = None
            last = None
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    continue
                stamp = frame.pts * frame.time_base
                if origin is None:
                    origin = stamp
                relative = float(stamp - origin)
                if last is not None and stamp <= last:
                    raise ValueError("non-monotone native PTS in motion review")
                last = stamp
                if window_start <= relative <= window_end:
                    frames.append(frame.to_ndarray(format="rgb24"))
                    timestamps.append(relative)
                if relative > window_end:
                    break
        if len(frames) < 4 or len(set(timestamps)) != len(timestamps):
            raise ValueError("fewer than four distinct native frames in adjacent window")
        positions = np.linspace(0, len(frames) - 1, num=4).round().astype(int)
        decoded_rows.append([(frames[i], timestamps[i]) for i in positions])

    canvas = Image.new("RGB", (640, 214), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), "Adjacent motion window · native PTS 1–3 seconds", fill="white")
    for row_index, selected in enumerate(decoded_rows):
        for column, (array, stamp) in enumerate(selected):
            tile = Image.fromarray(array).convert("RGB").resize(
                (160, 88), Image.Resampling.LANCZOS
            )
            x, y = column * 160, 18 + row_index * 98
            canvas.paste(tile, (x, y))
            draw.text((x + 2, y + 2), f"{stamp:.3f}s", fill="white")
    output = io.BytesIO()
    canvas.save(output, format="JPEG", quality=86, optimize=True)
    payload = output.getvalue()
    with _lock:
        _motion_cache[pair_id] = payload
    return payload


def _first_strip(pair_id):
    relative = _first_images[pair_id]
    path = (RESULTS / relative).resolve()
    if not path.is_relative_to(RESULTS.resolve()) or not path.is_file():
        raise FileNotFoundError("contact sheet is unavailable")
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 17), fill="black")
    draw.text((4, 2), "Blind source pair · first window", fill="white")
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=88, optimize=True)
    return output.getvalue()


def _motion_unavailable():
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (640, 100), "#222222")
    draw = ImageDraw.Draw(image)
    draw.text(
        (12, 32),
        "Adjacent native frames unavailable; assess the first window and note limits.",
        fill="white",
    )
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=86, optimize=True)
    return output.getvalue()


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>B8 blind content review</title>
<style>
body{font:16px system-ui;margin:18px auto;max-width:920px;padding:0 14px;background:#111;color:#eee}
header{position:sticky;top:0;background:#111;padding:8px 0;z-index:2}
img{width:100%;height:auto;background:#222;margin:7px 0}
.muted{color:#bbb;font-size:14px}.buttons{display:flex;gap:8px;flex-wrap:wrap}
button{padding:10px 14px;font-size:16px}textarea{width:100%;height:58px}
</style>
<header><strong>B8 blind review</strong> · <span id="progress"></span></header>
<p class="muted">Compare both rows at the first window and in adjacent motion. Mark same source only when the frames support a shared source scene; visual similarity alone is insufficient. Choose uncertain when evidence is insufficient. Queue order and identifiers are opaque; split and route details are hidden.</p>
<div id="app">Loading queue…</div>
<script>
let queue=[],index=0;
function escapeHtml(value){return String(value).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]))}
async function load(){queue=await(await fetch('/api/queue')).json();index=queue.findIndex(x=>!x.decision);if(index<0)index=0;render()}
async function render(){
 if(!queue.length){document.querySelector('#app').textContent='Queue unavailable';return}
 const item=queue[index];
 document.querySelector('#progress').textContent=`${index+1}/${queue.length} · ${queue.filter(x=>x.decision).length} reviewed`;
 document.querySelector('#app').innerHTML=`<p class="muted">Pair ${index+1} of ${queue.length} · ${item.decision||'unreviewed'}</p>
 <img src="${item.image_url}?view=first" alt="First-window comparison">
 <img src="${item.image_url}?view=motion" alt="Adjacent native motion comparison">
 <label>Decision</label><div class="buttons">
 <button onclick="save('same_source')">Same source</button>
 <button onclick="save('different')">Different</button>
 <button onclick="save('uncertain')">Uncertain</button></div>
 <label for="reason">Reason / visible cue</label><textarea id="reason">${escapeHtml(item.reason||'')}</textarea>
 <div class="buttons"><button onclick="move(-1)">Previous</button><button onclick="move(1)">Next</button><button onclick="resume()">Next unreviewed</button></div>`;
}
async function save(decision){
 const reason=document.querySelector('#reason').value;
 if((decision==='same_source'||decision==='uncertain')&&!reason.trim()){alert('Please record the visual cue or why the pair is uncertain.');return}
 const item=queue[index];
 const response=await fetch('/api/decision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pair_id:item.pair_id,visual_decision:decision,reason})});
 const result=await response.json();if(!response.ok){alert(result.error||'Save failed');return}
 item.decision=decision;item.reason=reason;render()
}
function move(step){index=(index+step+queue.length)%queue.length;render()}
function resume(){let next=queue.findIndex((x,i)=>i>=index&&!x.decision);if(next<0)next=queue.findIndex(x=>!x.decision);if(next>=0)index=next;render()}
load();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if parsed.path == "/api/queue":
            with _lock:
                data = json.dumps(_queue).encode()
            return self._send(200, data, "application/json")
        if parsed.path == "/api/progress":
            with _lock:
                counts = Counter(row["visual_decision"] for row in _decisions.values())
                data = json.dumps({"reviewed": len(_decisions), "total": len(_queue),
                                   "labels": counts}).encode()
            return self._send(200, data, "application/json")
        if parsed.path.startswith("/image/"):
            pair_id = parsed.path.rsplit("/", 1)[-1]
            if pair_id not in _pair_sources:
                return self._send(404, b"unknown pair", "text/plain")
            view = parse_qs(parsed.query).get("view", ["first"])[0]
            try:
                if view == "motion":
                    try:
                        payload = _motion_strip(pair_id)
                    except Exception:
                        payload = _motion_unavailable()
                else:
                    payload = _first_strip(pair_id)
                if not payload:
                    raise FileNotFoundError("contact sheet is unavailable")
                return self._send(200, payload, "image/jpeg")
            except Exception as error:
                return self._send(422, str(error).encode(), "text/plain; charset=utf-8")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/decision":
            return self._send(404, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 8192:
                raise ValueError("invalid request length")
            payload = json.loads(self.rfile.read(length))
            pair_id = payload["pair_id"]
            decision = payload["visual_decision"]
            reason = str(payload.get("reason", "")).strip()
            if pair_id not in _pair_sources or decision not in ALLOWED_DECISIONS:
                raise ValueError("unknown pair or invalid decision")
            if decision in {"same_source", "uncertain"} and not reason:
                raise ValueError("reason required for same_source or uncertain")
            with _lock:
                _decisions[pair_id] = {
                    "pair_id": pair_id,
                    "visual_decision": decision,
                    "reason": reason,
                }
                rows = sorted(_decisions.values(), key=lambda row: row["pair_id"])
                temporary = DECISIONS.with_suffix(".tmp")
                with temporary.open("w", newline="") as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=["pair_id", "visual_decision", "reason"],
                        lineterminator="\n",
                    )
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.chmod(0o600)
                temporary.replace(DECISIONS)
            return self._send(200, b'{"saved":true}', "application/json")
        except Exception as error:
            return self._send(
                400,
                json.dumps({"error": str(error)}).encode(),
                "application/json",
            )

    def log_message(self, format_string, *args):
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18743)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("blind review server must bind to loopback only")
    _load_queue()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(json.dumps({
        "host": args.host,
        "port": args.port,
        "queue_rows": len(_queue),
        "decision_file": str(DECISIONS),
    }), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
