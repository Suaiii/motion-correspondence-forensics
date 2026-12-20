"""Encode two independent native-domain views and verify presentation frame correspondence."""
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
from time import perf_counter

import av
import numpy as np
import torch

from cache_native_pairs import normalize_pixels
from core import report, require, sha

COLOR = ('color_range', 'color_space', 'color_primaries', 'color_transfer', 'chroma_location')
GEOMETRY = ('width', 'height', 'pix_fmt', 'sample_aspect_ratio', 'field_order')


def probe(path):
    raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams',
        '-of', 'json', str(path),
    ], timeout=45)
    stream, = json.loads(raw)['streams']
    require(not stream.get('side_data_list') and not stream.get('tags', {}).get('rotate'),
            'Rotation or other stream side data requires separate review')
    return stream


def encode_command(source, output, stream, config, crf):
    precision = Fraction(stream['time_base']).denominator
    command = [
        'ffmpeg', '-nostdin', '-v', 'error', '-noautorotate', '-threads', '1',
        '-i', str(source), '-map', '0:v:0', '-map_metadata', '-1', '-map_chapters', '-1',
        '-an', '-sn', '-dn', '-vsync', '0', '-c:v', 'libx264',
        '-threads', '1', '-preset', config['preset'], '-crf', str(crf),
        '-pix_fmt', stream['pix_fmt'], '-enc_time_base', f'1:{precision}',
        '-video_track_timescale', str(precision), '-g', str(config['gop']),
        '-keyint_min', str(config['gop']), '-sc_threshold', '0',
    ]
    for key, opt in zip(COLOR, ('color_range', 'colorspace', 'color_primaries', 'color_trc', 'chroma_sample_location')):
        if stream.get(key) not in (None, 'unknown', 'unspecified'):
            command.extend((f'-{opt}', stream[key]))
    return command + ['-f', 'mp4', str(output)]


def decode_grid(path, stream_info):
    all_pts, prefix = [], []
    native_geometry = stream_info['width'], stream_info['height']
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            require(frame.pts is not None and frame.time_base is not None, 'Frame lacks native PTS')
            t = frame.pts * frame.time_base
            require(not all_pts or t > all_pts[-1], 'PTS are not strictly increasing')
            require((frame.width, frame.height) == native_geometry and frame.format.name == stream_info['pix_fmt'],
                    'Decoded geometry or pixel format changed in stream')
            all_pts.append(t)
            if len(all_pts) == 1 or all_pts[-2] - all_pts[0] < Fraction(7, 8):
                image = frame.to_ndarray(format='rgb24')
                h, w = image.shape[:2]
                side = min(h, w)
                y, x = (h-side)//2, (w-side)//2
                prefix.append(image[y:y+side, x:x+side].copy())
    require(len(all_pts) >= 8 and all_pts[-1]-all_pts[0] >= Fraction(7, 8),
            'Incomplete time window')
    offsets = [t-all_pts[0] for t in all_pts]
    brackets, pixels = [], []
    for j in range(8):
        target = Fraction(j, 8)
        hi = bisect_left(offsets, target)
        lo = hi if offsets[hi] == target else hi-1
        weight = Fraction(0) if lo == hi else (target-offsets[lo])/(offsets[hi]-offsets[lo])
        brackets.append((lo, hi, str(weight)))
        if lo == hi:
            pixels.append(prefix[hi])
        else:
            f = float(weight)
            pixels.append(np.rint(prefix[lo]*(1-f)+prefix[hi]*f).astype(np.uint8))
    return all_pts[0], offsets, brackets, normalize_pixels(pixels)


def common_metadata(stream):
    data = {k: stream.get(k) for k in GEOMETRY + COLOR}
    if data['sample_aspect_ratio'] in (None, '0:1', 'N/A'):
        data['sample_aspect_ratio'] = '1:1'
    if data['field_order'] in (None, 'unknown'):
        data['field_order'] = 'progressive'
    return data


def prepare_video(row, temporary, config, *, encode_timeout=240):
    started = perf_counter()
    source = Path(row['path']).resolve(strict=True)
    t = perf_counter()
    require(sha(source) == row['expected_sha256'], 'Original bytes disagree with qualification')
    read_s = perf_counter()-t
    original = probe(source)
    require(all(original.get(k) == row['stream'][k]
                for k in ('width', 'height', 'pix_fmt', 'codec_name', 'time_base', 'avg_frame_rate')),
            'Original stream disagrees with qualification')
    first, pts, brackets, clean = decode_grid(source, original)
    timebase = Fraction(original['time_base'])
    require(first == row['window_start_pts'] * timebase, 'Original trim origin differs from cache')
    require(all(first + pts[i] == p * timebase for i, p in zip(row['dense_ordinals'], row['dense_pts'], strict=True)),
            'Archived native ordinals/PTS do not refer to this source')
    motion = clean.diff(dim=0).abs().mean().item()*255
    views = [clean]
    changes = {}
    peak = 0
    with tempfile.TemporaryDirectory(dir=temporary, prefix='encode-') as scratch:
        for crf in config['crf']:
            out = Path(scratch)/f'crf{crf}.mp4'
            command = encode_command(source, out, original, config, crf)
            t = perf_counter()
            try:
                subprocess.run(command, check=True, timeout=encode_timeout, capture_output=True)
            except subprocess.TimeoutExpired as error:
                stderr = error.stderr or b''
                report(temporary.parent / f'encode-timeout-{hashlib.sha256(str(source).encode()).hexdigest()[:16]}-{crf}.json',
                       dict(sample_id=row['sample_id'], ancestor=row['ancestor_id'], stage='native',
                            command=command, timeout_s=encode_timeout, elapsed_s=perf_counter()-t,
                            stderr=stderr.decode('utf-8', errors='replace')))
                raise
            encoding_s = perf_counter()-t
            derived = probe(out)
            require(derived['codec_name'] == 'h264' and common_metadata(original) == common_metadata(derived),
                    f'CRF {crf}: geometry, field order or color contract changed')
            _, relative, mapping, normalized = decode_grid(out, derived)
            require(relative == pts and mapping == brackets
                    and Fraction(derived['duration_ts'])*Fraction(derived['time_base']) ==
                        Fraction(original['duration_ts'])*timebase,
                    f'CRF {crf}: presentation frame correspondence or duration changed')
            delta = (normalized-clean)*255
            t = perf_counter()
            code_sha = sha(out)
            read_s += perf_counter()-t
            size = out.stat().st_size
            peak = max(peak, size)
            changes[str(crf)] = dict(sha256=code_sha, command=command, bytes=size,
                bitrate=int(derived['bit_rate']), frame_count=len(relative), relative_pts_match=True,
                mae=delta.abs().mean().item(), mse=delta.square().mean().item(), encode_s=encoding_s)
            if encode_timeout != 240:
                changes[str(crf)].update(duration=str(Fraction(derived['duration_ts']) *
                    Fraction(derived['time_base'])), geometry=common_metadata(derived),
                    exact_grid_match=True)
            views.append(normalized)
            out.unlink()
    pts_text = list(map(str, pts))
    return torch.stack(views), dict(sample_id=row['sample_id'], ancestor_id=row['ancestor_id'],
        role=row['archive_role'], source=row['real_source'] or row['generator'],
        source_video_id=row['source_video_id'], source_sha256=row['expected_sha256'],
        source_bitrate=int(original['bit_rate']), source_codec=original['codec_name'],
        source_rate=original['avg_frame_rate'], time_base=original['time_base'],
        geometry=common_metadata(original), frame_count=len(pts), first_pts=str(first),
        relative_pts=pts_text, pts_sha256=hashlib.sha256('\n'.join(pts_text).encode()).hexdigest(),
        **({'duration': str(Fraction(original['duration_ts']) * timebase)}
           if encode_timeout != 240 else {}),
        brackets=brackets, motion_mae=motion, outputs=changes, temp_peak_bytes=peak,
        sha_io_s=read_s, service_s=perf_counter()-started)
