"""Count published records only, never fetch video, weights, frames or masks."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from urllib.request import urlopen

REVISION = '2ee8f98a94ef41e25cf548b6763570d125ce0f5d'
ROOT = 'https://huggingface.co/datasets/hi-paris/FakeParts/resolve/' + REVISION + '/'
TARGETS = ('t2v__hunyuanvid', 't2v__wan21', 'inpainting__propainter', 'inpainting__diffueraser',
           'inpainting__rovi', 'extrapolation__cosmos2', 'interpolation__framer', 'outpainting__akira')


def records(path, hashes):
    digest = sha256()
    with urlopen(ROOT + path, timeout=40) as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)
    hashes[path] = digest.hexdigest()


def main():
    hashes, real, selected = {}, {}, {}
    sizes, formats = Counter(), defaultdict(Counter)
    for row in records('metadata.jsonl', hashes):
        method = row['task'] + '__' + row['method']
        sizes[method] += 1
        key = row['width'], row['height'], row['fps']
        formats[method][key] += 1
        if row['label'] == 'real':
            assert row['file_name'] not in real
            real[row['file_name']] = (key, row['frame_count'])
        elif method in TARGETS:
            assert row['sample_id'] not in selected
            selected[row['sample_id']] = key, row['frame_count'], row['file_name']
    real_formats = Counter(k for k, _ in real.values())

    def audit(method):
        totals, statuses, sources, seen = Counter(), Counter(), set(), set()
        for r in records('manifests/' + method + '.jsonl', hashes):
            key, count, name = selected[r['sample_id']]
            assert r['file_name'] == name and r['sample_id'] not in seen
            seen.add(r['sample_id'])
            statuses[r['pairing_status']] += 1
            for field in ('prompt', 'mask', 'generation_parameters', 'source_video'):
                totals[field] += int(bool(r.get(field)))
            if r.get('source_video') in real:
                ref = r['source_video']
                sources.add(ref)
                totals['source_link_in_real'] += 1
                totals['same_size_fps_and_frames'] += int(real[ref] == (key, count))
                totals['also_fps_ge_8'] += int(real[ref] == (key, count) and key[2] >= 8)
        assert len(seen) == sizes[method]
        return method, dict(records=len(seen), distinct_source_paths=len(sources), pairing_status=dict(statuses),
                            manifest_fields=dict(totals), declared_formats=len(formats[method]),
                            largest_formats=[dict(width=w, height=h, fps=fps, videos=n, real_in_cell=real_formats[w,h,fps])
                                             for (w,h,fps), n in formats[method].most_common(3)],
                            real_records_in_shared_formats=sum(real_formats[k] for k in formats[method]),
                            target_records_in_shared_formats=sum(n for k,n in formats[method].items() if real_formats[k]))
    with ThreadPoolExecutor(3) as pool:
        result = dict(pool.map(audit, TARGETS))
    print(json.dumps(dict(dataset='hi-paris/FakeParts', revision=REVISION, rows=sum(sizes.values()),
                          real=len(real), real_by_method={k:v for k,v in sizes.items() if k.startswith('real__')},
                          sources_sha256=hashes, methods=result, media_fetched=0,
                          interpretation='Published metadata only. No native PTS, original encoding, upstream isolation, or eligibility verified.'),
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
