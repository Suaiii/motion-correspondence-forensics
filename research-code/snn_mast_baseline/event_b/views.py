"""Frozen X-CLIP features for two matched resizes and the verified CRF32 renders."""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from base import CFG, COMMIT, DATA, HERE, LOCK, atomic, check, digest, exclusive, put, read, room, sha, source
from transcode import COHORT, FOLDER, inputs, paths, sample
import original as clean_impl
from original import META, KEYS, BATCH, SHARD

SHAPES = {"residual": (8,7,14,14), "video": (512,), "trajectory": (16,)}
VIEWS = ('crf32','scale320','scale480')
sys.path.insert(0,str(HERE.parent))


def _native_rgb(row: dict) -> tuple[torch.Tensor, list[str]]:
    """Decode exactly the eight sealed native ordinals from the source file."""
    import av

    check(sha(row["path"]) == row["expected_sha256"], "media changed")
    wanted = [int(x) for x in row["ordinals"]]
    pts: list[str] = []
    frames: dict[int, torch.Tensor] = {}
    with av.open(str(row["path"])) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if index not in wanted:
                continue
            stamp = str(frame.pts * frame.time_base)
            pts.append(stamp)
            image = frame.to_ndarray(format="rgb24")
            check(hashlib.sha256(image.tobytes()).hexdigest()
                  == row["rgb_sha256"][len(pts) - 1], "native RGB mismatch")
            frames[index] = torch.from_numpy(image)
            if len(frames) == len(wanted):
                break
    check(len(frames) == 8 and pts == row["native_pts"], "native frame selection")
    return torch.stack([frames[index] for index in wanted]), pts


def _as_224(rgb: torch.Tensor, short_edge: int | None = None) -> torch.Tensor:
    """Resize uint8 [T,H,W,3] to the archived float32 [T,3,224,224]."""
    check(rgb.ndim == 4 and rgb.shape[0] == 8 and rgb.shape[-1] == 3, "RGB shape")
    x = rgb.permute(0, 3, 1, 2).float().div_(255)
    if short_edge is not None:
        height, width = x.shape[-2:]
        scale = short_edge / min(height, width)
        target = (max(1, round(height * scale)), max(1, round(width * scale)))
        x = F.interpolate(x, size=target, mode="bilinear", align_corners=False,
                          antialias=True)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False,
                      antialias=True)
    return x.contiguous()


def _metadata(x: torch.Tensor, rows: list[dict], view: str,
              render_meta: list[dict]) -> list[dict]:
    """Reuse the clean descriptive diagnostics and bind the view contract."""
    values = clean_impl.frame_metadata(x, rows)
    for row, extra, item in zip(values, render_meta, rows, strict=True):
        row["condition"] = view
        row["render"] = extra
        row["native_pts"] = item["native_pts"]
    return values


def _validate(batch: dict, rows: list[dict], view: str) -> None:
    check(len(batch["rows"]) == len(rows), "cache row count")
    for got, source_row in zip(batch["rows"], rows, strict=True):
        check(all(got[k] == source_row[k] for k in META), "cache identity")
        check(got["condition"] == view and got["native_pts"] == source_row["native_pts"],
              "cache view or native PTS")
    for key, shape in SHAPES.items():
        tensor = batch[key]
        check(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32 and
              tensor.device.type == "cpu" and tensor.shape == (len(rows), *shape) and
              torch.isfinite(tensor).all().item(), f"{key} tensor")
    z = batch["residual"]
    check(z.amin().item() >= 0 and not z[:, 0, :5].count_nonzero().item() and
          not z[:, 1, 4].count_nonzero().item() and not z[:, 1, 6].count_nonzero().item(),
          "residual sign or padding")


def _pack(parts: list[dict]) -> dict:
    return dict(rows=[row for part in parts for row in part["rows"]],
                **{key: torch.cat([part[key] for part in parts]) for key in KEYS})


def _emit(path: Path, record: dict) -> None:
    size = sum(value.numel() * value.element_size()
               for key, value in record.items() if key in KEYS)
    room(size + 32 * 2**20)
    with atomic(path) as handle:
        torch.save(record, handle)


def _load(path: Path, rows: list[dict], view: str) -> dict:
    record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _validate(record, rows, view)
    return record


def _forward(model, clips: torch.Tensor) -> dict:
    clips = clips.contiguous()
    return clean_impl.forward(model, clips)


def select(view):
    docs, fails = inputs()
    if view == 'crf32':
        skipped = {d['sample_id'] for d in fails}
        selected = [x for x in docs if x['sample_id'] not in skipped]
    else:
        counts = Counter()
        selected = []
        for x in sorted(docs,key=lambda d:digest(CFG['format_prefix']+d['sample_id'])):
            s = source(x)
            maximum = CFG['format_counts'].get(s,CFG['format_counts']['other'])
            if counts[s]<maximum:
                counts[s] += 1
                selected.append(x)
        fails = []
    check(len(selected)==(10544 if view=='crf32' else 1208),'subset count')
    return sample(selected,8), fails


def render(row, view):
    if view=='crf32':
        import av
        path, marker = paths(row['sample_id'])
        record = read(marker)
        check(record['sample_id']==row['sample_id'] and record['original']==row['expected_sha256']
              and record['pts']==row['native_pts'] and sha(path)==record['sha256'],'CRF identity')
        pts, frames = [], []
        with av.open(str(path)) as clip:
            stream = clip.streams.video[0]
            stream.thread_count = 1
            for i,fr in enumerate(clip.decode(stream)):
                if i not in row['ordinals']:
                    continue
                pts.append(str(fr.pts*fr.time_base))
                frames.append(torch.from_numpy(fr.to_ndarray(format='rgb24')))
                if len(frames)==8:
                    break
        check(pts==row['native_pts'],'wrong CRF PTS')
        return _as_224(torch.stack(frames)),dict(render='h264',rendered_pts=pts,
            rendered_sha256=record['sha256'],**CFG['h264'])
    rgb,pts = _native_rgb(row)
    short = int(view[5:])
    return _as_224(rgb, short),dict(render='scale',short_edge=short,rendered_pts=pts)


class Clips:
    def __init__(self, rows, view):
        self.rows, self.view = rows, view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        x, info = render(row, self.view)
        return row['sample_id'], x, info


def collate(batch):
    return [s for s,_,_ in batch], torch.stack([x for _,x,_ in batch]), [v for _,_,v in batch]


def loader(rows, view, workers=8):
    return torch.utils.data.DataLoader(Clips(rows,view),batch_size=BATCH,shuffle=False,
        num_workers=workers,collate_fn=collate,prefetch_factor=2,worker_init_fn=clean_impl.cpu_setup,
        pin_memory=workers==8,multiprocessing_context='forkserver',drop_last=False)


def cpu_test():
    torch.set_num_threads(1)
    scaled = None
    for view in VIEWS:
        selected, fails = select(view)
        if view.startswith('scale'):
            keys = [x['sample_id'] for x in selected]
            check(scaled in (None,keys),'unpaired resizes')
            scaled = keys
        tested = 0
        for ids, clips, meta in loader(selected[:128],view,workers=3):
            batch = selected[tested:tested+len(ids)]
            check(ids==[x['sample_id'] for x in batch] and
                  [x['rendered_pts'] for x in meta]==[x['native_pts'] for x in batch], 'ID-PTS mismatch')
            check(clips.shape==(8,8,3,224,224) and torch.isfinite(clips).all().item(),'input shape')
            if not tested:
                for i,x in enumerate(batch):
                    image, detail = render(x,view)
                    check(torch.equal(clips[i],image) and detail==meta[i],'direct decode')
            tested += len(ids)
        check(tested==128,'engineering sample')
        print(view, len(selected),len(fails), tested, 'CPU passed', flush=True)


def replay(model,batch,rows,view,starts):
    n = 0
    for i in starts:
        subset = rows[i:i+BATCH]
        inputs = [render(r,view) for r in subset]
        clips = torch.stack([x for x,_ in inputs])
        feats = _forward(model,clips)
        check(all(torch.equal(batch[k][i:i+BATCH],feats[k]) for k in KEYS),('replay',i))
        check([d['render'] for d in batch['rows'][i:i+BATCH]]==[m for _,m in inputs],'render metadata')
        n += len(subset)
    return n


def extract(model,view):
    rows, failures = select(view)
    if view=='crf32':
        rec = read(FOLDER/'all.json')
        check(rec['verified'] and rec['completed']==len(rows) and rec['failed']==failures,'render not verified')
    cache = read(DATA/'clean.ready.json')
    check(cache['verified'] and cache['cohort']==COHORT,'clean unavailable')
    folder = DATA/'views'/view
    folder.mkdir(exist_ok=True,parents=True)
    version = dict(commit=COMMIT,cohort=COHORT,script=sha(HERE/'views.py'),view=view,batch=BATCH,
        torch=str(torch.__version__),features=CFG['features_sha256'],weights=CFG['xclip_sha256'],
        clean_sha256=cache['sha256'],render_receipt=sha(FOLDER/'all.json') if view=='crf32' else '')
    if (folder/'identity.json').exists():
        check(read(folder/'identity.json')==version,'view version')
    else:
        put(folder/'identity.json',version)
    start = time.monotonic()
    intervals = [(0,128)]+[(s,min(s+SHARD,len(rows))) for s in range(128,len(rows),SHARD)]
    parts = []
    done = 0
    for lo,hi in intervals:
        marker, path = folder/f'{lo}.json', folder/f'{lo}.pt'
        if not marker.exists():
            break
        meta = read(marker)
        check(meta['version']==version and meta['sha256']==sha(path) and meta['completed']==hi,'prior shard')
        parts.append(_load(path,rows[lo:hi],view))
        done = hi
    resumed = done
    if done<len(rows):
        batches = []
        lo, hi = intervals[len(parts)]
        for ids, clips, render_info in loader(rows[done:],view):
            batch = rows[done:done+len(ids)]
            check(ids==[x['sample_id'] for x in batch],'render ordering')
            features = _forward(model,clips)
            batches.append(dict(rows=_metadata(clips,batch,view,render_info),**features))
            done += len(ids)
            if done!=hi:
                continue
            path = folder/f'{lo}.pt'
            part = _pack(batches)
            subset = rows[lo:hi]
            _validate(part,subset,view)
            _emit(path,part)
            verified = _load(path,subset,view)
            check(all(torch.equal(part[k],verified[k]) for k in KEYS) and part['rows']==verified['rows'],
                  'view round trip')
            tested = replay(model,verified,subset,view,range(0,128,BATCH) if lo==0 else [0])
            parts.append(verified)
            elapsed = time.monotonic()-start
            record = dict(version=version,sha256=sha(path),tested=tested,completed=done,n=hi-lo,
                          seconds=elapsed,eta_s=elapsed*(len(rows)-done)/(done-resumed), free=room())
            put(folder/f'{lo}.json',record)
            put(folder/'progress.json',record)
            print(view,done,len(rows),round(record['eta_s']),'s',flush=True)
            batches = []
            if done<len(rows):
                lo,hi = intervals[len(parts)]
    check(done==len(rows) and len(parts)==len(intervals),'incomplete')
    result = _pack(parts)
    path = DATA/(view+'.pt')
    _emit(path,result)
    final = _load(path,rows,view)
    check(all(torch.equal(result[k],final[k]) for k in KEYS) and final['rows']==result['rows'],'release')
    n = replay(model,final,rows,view,list(range(0,128,BATCH))+[((done-1)//BATCH)*BATCH])
    summary = dict(**version,sha256=sha(path),verified=True,n=done,requested=done+len(failures),failed=failures,
                   counts=dict(Counter(map(source,rows))),final_replayed=n,resumed=resumed,
                   tested_shards=sum(read(folder/f'{s}.json')['tested'] for s,_ in intervals),
                   seconds=time.monotonic()-start,free=room())
    put(DATA/(view+'.ready.json'),summary)
    print(view,done,'verified',flush=True)


def gpu_views():
    check(read(DATA/'views.cpu.json')['commit']==COMMIT and read(FOLDER/'all.json')['verified'],
          'CPU tests required')
    with LOCK.open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        uuid = subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],
                                       text=True).splitlines()[0].strip()
        for _ in range(10):
            if uuid not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                                                     '--format=csv,noheader'],text=True).splitlines():
                break
            time.sleep(1)
        else:
            raise RuntimeError('GPU busy')
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        check(not torch.cuda.is_initialized(),'early CUDA')
        with torch.inference_mode():
            net = clean_impl.get_model()
            for view in VIEWS:
                marker = DATA/(view+'.ready.json')
                if marker.exists():
                    m = read(marker)
                    check(m['verified'] and m['commit']==COMMIT and sha(DATA/(view+'.pt'))==m['sha256'],
                          'stale view')
                else:
                    extract(net,view)


if __name__ == '__main__':
    with exclusive('views'):
        if sys.argv[1:] == ['viewtest']:
            cpu_test()
            put(DATA/'views.cpu.json',dict(commit=COMMIT,verified=True,per_view=128))
        elif sys.argv[1:] == ['views']:
            gpu_views()
        else:
            raise ValueError('mode')


