"""Read public metadata only. Run with Python 3.10+ and redirect stdout to a receipt."""
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import Request, urlopen

RA = 'https://raw.githubusercontent.com/Shuo-Liang-0111/RA-Bench/a979505a2703a8304fd69358b71b6988732db850/'
RA_HF = 'https://huggingface.co/api/datasets/liangshuo0111/RA-Bench/tree/5c39eda71afe5eb7f66070f64221ea1c69dcb018'
SYNTH = 'https://raw.githubusercontent.com/rorobertostring/SynthForensics/610aac8253cc6e5f829aeea099136c648191c29e/'
FF = 'https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/'
UNIC_REV = 'bc436358e552eccc2654280467753f5bf81ec2dc'
UNIC = 'https://huggingface.co/api/datasets/KlingTeam/UNICBench/tree/' + UNIC_REV
SYNTH_INDEX = 'https://huggingface.co/api/datasets/SynthForensics/SynthForensics/tree/'
HERE = Path(__file__).resolve().parent
MAX_BYTES = 5_000_000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    """All callers name metadata resources, never resolve a video or image."""
    rec = {'url': url}
    try:
        req = Request(url, headers={'User-Agent': 'public-metadata-audit'})
        with urlopen(req, timeout=12) as response:
            body = response.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError('metadata byte limit exceeded')
            rec.update(status=response.status, bytes=len(body), sha256=sha(body),
                       next=response.headers.get('Link'))
        return rec, body.decode('utf-8-sig')
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        rec.update(status=getattr(exc, 'code', None), error=str(exc))
        return rec, None


def pages(url):
    receipts, entries = [], []
    while url:
        rec, text = fetch(url)
        receipts.append(rec)
        if text is None:
            return receipts, None
        entries.extend(json.loads(text))
        match = re.search(r'<([^>]+)>;\s*rel="next"', rec.get('next') or '')
        url = match[1] if match else None
        if url and not url.startswith('https://huggingface.co/api/datasets/'):
            raise ValueError('unexpected pagination endpoint')
    return receipts, entries


def parent_key(url):
    if not url:
        return None
    p = urlsplit(url)
    host = p.netloc.lower().removeprefix('www.').removeprefix('m.')
    if p.scheme not in {'http', 'https'} or not host or not p.path.strip('/'):
        return None
    args = dict(parse_qsl(p.query))
    path = p.path.rstrip('/')
    if host in {'youtube.com', 'youtu.be'}:
        match = re.fullmatch(r'/(?:(?:shorts|embed|live)/)?([\w-]{11})', path)
        video_id = args.get('v') if path == '/watch' else (match[1] if match else None)
        return 'youtube:' + video_id if video_id and re.fullmatch(r'[\w-]{11}', video_id) else None
    if host == 'dvidshub.net':
        match = re.match(r'/video/(\d+)(?:/|$)', path)
        return 'dvids:' + match[1] if match else None
    keep = [(k, v) for k, v in parse_qsl(p.query) if not k.startswith('utm_')
            and k not in {'t', 'start', 'end', 'si', 'fbclid', 'gclid'}]
    return host + path + ('?' + urlencode(sorted(keep)) if keep else '')


def as_rows(text):
    reader = csv.DictReader(io.StringIO(text))
    return list(reader), reader.fieldnames


def unique(rows, fields):
    keys = [tuple(row[key] for key in fields) for row in rows]
    return len(keys) - len(set(keys))


def matches(text, pattern):
    return [{'line': n, 'text': line.strip()[:270]} for n, line in enumerate(text.splitlines(), 1)
            if re.search(pattern, line, re.I)][:26] if text else None


def parent_summary(ids, parents, rights):
    groups = defaultdict(list)
    for clip in sorted(ids):
        groups[parents.get(clip)].append(clip)
    unknown = groups.pop(None, [])
    return {'scenes': len(ids), 'resolved_scenes': len(ids) - len(unknown),
            'unknown_scenes': len(unknown), 'parent_keys': len(groups),
            'cluster_size_histogram': dict(Counter(map(len, groups.values()))),
            'source_types_by_scene': dict(Counter(rights.get(i, {}).get('source_type', '') for i in ids)),
            'parent_namespaces': dict(Counter(k.split(':', 1)[0] if ':' in k.split('/')[0]
                                               else k.split('/')[0] for k in groups)),
            'largest_clusters': [{'parent': key, 'scenes': clips} for key, clips in
                                 sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))[:5]]}


def overlap(a, b):
    return len(a & b)


def audit_ra(text, index):
    last, last_fields = as_rows(text['ra_last'])
    main, main_fields = as_rows(text['ra_main'])
    human, human_fields = as_rows(text['ra_human'])
    rights_rows, rights_fields = as_rows(text['ra_rights'])
    rights = {row['norm_clip_id']: row for row in rights_rows}
    real_main = {r['norm_clip_id']: r for r in main if r['label'] == 'real'}
    parents = {clip: parent_key(row['source_url']) for clip, row in rights.items()}
    generators = sorted({r['source_key'] for r in last if r['benchmark_role'] == 'RA-Bench'} - {'real'})
    last_keys = ('condition', 'source_key', 'norm_clip_id')
    duplicates = {'last_item': unique(last, ('item_id',)), 'last_role_key': unique(last, last_keys),
                  'main_item': unique(main, ('item_id',)), 'main_role_key': unique(main, ('source_key', 'norm_clip_id')),
                  'human_item': unique(human, ('item_id',)), 'rights_clip': len(rights_rows) - len(rights)}
    if any(duplicates.values()):
        raise ValueError(f'ambiguous row keys: {duplicates}')
    eligible_rows = {tuple(r[k] for k in last_keys): r for r in last
                     if r['benchmark_role'] == 'RA-Bench' and r['condition'] in {'T0', 'T1'}
                     and r['release_mode'] in {'media', 'canonical_reference'} and r['media_path']}
    full_clips = {r['norm_clip_id'] for r in last if r['source_key'] == 'real'}
    cohorts = {gen: {clip for clip in full_clips if all((t, role, clip) in eligible_rows
               for t in ('T0', 'T1') for role in ('real', gen))} for gen in generators}
    clips = set.intersection(*cohorts.values())
    target_rows = [r for (_, role, clip), r in eligible_rows.items() if clip in clips and role in ['real', *generators]]
    path_sets = {t: {r['media_path'] for r in target_rows if r['condition'] == t} for t in ('T0', 'T1')}
    index_paths = {x['path'] for x in index if x['type'] == 'file' and x.get('size', 0) > 0} if index is not None else None
    main_paths = {r['media_path'] for r in main if r['media_path']}
    human_paths = {r[k] for r in human for k in ('generated_media_path', 'paired_real_media_path') if r[k]}
    human_scenes = {r['norm_clip_id'] for r in human}
    human_gen_clip = {(r['source_key'], r['norm_clip_id']) for r in human}
    human_parents = {parents.get(clip) for clip in human_scenes} - {None}
    selected_parents = {parents.get(clip) for clip in clips} - {None}
    main_role_rows = {(r['source_key'], r['norm_clip_id']): r for r in main}
    exact_main_t0 = sum(
        all(main_role_rows.get((r['source_key'], r['norm_clip_id']), {}).get(field) == r[field]
            for field in ('label', 'media_path'))
        for r in target_rows if r['condition'] == 'T0'
    )
    t0_gen_clip = {(r['source_key'], r['norm_clip_id']) for r in target_rows
                   if r['condition'] == 'T0' and r['source_key'] != 'real'}
    prior_path = HERE.parents[1] / '2026-12-20-transfer' / 'RA_SCREEN.json'
    prior_raw = prior_path.read_bytes()
    prior = json.loads(prior_raw)
    real_keys = {r['norm_clip_id'] for r in main if r['label'] == 'real'}
    return {
        'schemas': {'lastmile': last_fields, 'main': main_fields, 'humanproof': human_fields, 'rights': rights_fields},
        'duplicate_keys': duplicates,
        'self_check_RA_SCREEN': {'prior_receipt_sha256': sha(prior_raw), 'prior_csv_sha256': prior['sha256'],
            'all_rows_equal': len(last) == prior['manifest_rows'], 'source_counts_equal':
            {k: len(v) for k, v in cohorts.items()} == prior['public_T0_T1_by_generator'],
            'same_scene_set_all_generators': all(v == clips for v in cohorts.values()),
            'four_cell_comparisons': sum(map(len, cohorts.values()))},
        'rights': {'main_real_scenes': len(real_keys), 'rights_rows': len(rights),
            'real_last_no_rights': len(full_clips - rights.keys()),
            'last_real_url_mismatches': sum(r['source_url'] != rights.get(r['norm_clip_id'], {}).get('source_url')
                                          for r in last if r['source_key'] == 'real'),
            'main_real_url_mismatches': sum(r['source_url'] != rights.get(r['norm_clip_id'], {}).get('source_url')
                                          for r in real_main.values()),
            'selected_status': dict(Counter(rights[i]['rights_review_status'] for i in clips)),
            'selected_basis': dict(Counter(rights[i]['rights_basis'] for i in clips)),
            'selected_attribution_required': dict(Counter(rights[i]['attribution_required'] for i in clips))},
        'parents': {'selected_public': parent_summary(clips, parents, rights),
                    'lastmile_full_definition': parent_summary(full_clips, parents, rights),
                    'main_public': parent_summary({c for c in real_keys if rights[c]['release_mode'] == 'media'}, parents, rights),
                    'main_full_definition': parent_summary(real_keys, parents, rights)},
        'public_index': {t: {'distinct_paths': len(ps),
                             'real_paths': len({r['media_path'] for r in target_rows if r['condition'] == t and r['source_key'] == 'real'}),
                             'indexed': None if index_paths is None else overlap(ps, index_paths),
                             'missing_examples': None if index_paths is None else sorted(ps - index_paths)[:10],
                             'same_path_in_main': overlap(ps, main_paths), 'same_path_in_humanproof': overlap(ps, human_paths)}
                         for t, ps in path_sets.items()},
        'task_overlap': {'humanproof_path_partition': {k: overlap(path_sets['T0'], {r[k] for r in human if r[k]})
                                                        for k in ('generated_media_path', 'paired_real_media_path')},
                         't0_main_same_role_scene_label_and_path': exact_main_t0,
                         'selected_scene_keys_in_main_real': overlap(clips, real_keys),
                         'selected_scene_keys_in_humanproof': overlap(clips, human_scenes),
                         'selected_parent_keys_in_humanproof': overlap(selected_parents, human_parents),
                         'selected_scenes_with_parent_in_humanproof': sum(parents.get(c) in human_parents for c in clips),
                         'remaining_if_all_humanproof_parent_clusters_removed':
                             parent_summary({c for c in clips if parents.get(c) in selected_parents - human_parents},
                                            parents, rights),
                         't0_generated_scene_source_pairs_in_humanproof': overlap(t0_gen_clip, human_gen_clip),
                         't0_t1_same_path': overlap(path_sets['T0'], path_sets['T1']),
                         'public_task_id_fields': [x for x in last_fields + main_fields + human_fields if re.search(r'(task|request|job)_id', x)],
                         'project_exact_overlap': None,
                         'project_overlap_limit': 'Nonsealed local summaries lack complete comparable parent IDs; no sealed lookup.'},
        'rights_sample': {clip: {k: rights[clip][k] for k in ('source_url','source_type','rights_basis','license_text')}
                          for clip in sorted(clips)[:5]},
    }


def audit_unic(index):
    if index is None:
        return None
    groups = defaultdict(set)
    for row in index:
        if row['type'] == 'file' and row.get('size', 0) > 0:
            prefix, _, name = row['path'].rpartition('/')
            if prefix.count('/') == 1:
                groups[prefix].add(name)
    observed = {'reference.mp4', 'anyv2v.mp4'}
    completed = {k: v for k, v in groups.items() if observed <= v and
                 {'propagation.png', 'propagation.jpg'} & v}
    return {'case_directories': len(groups), 'three_index_paths': len(completed),
            'with_origin_mp4': sum('origin.mp4' in v for v in completed.values()),
            'with_readme_original_avi_and_png': sum(
                {'original.avi', 'propagation.png', 'anyv2v.mp4'} <= v for v in groups.values()),
            'sample_paths': [f'{k}/{name}' for k in sorted(completed)[:1] for name in sorted(completed[k])]}


def main():
    urls = {
        'ra_last': RA + 'metadata/ra_bench_lastmile.csv', 'ra_main': RA + 'metadata/ra_bench_main.csv',
        'ra_human': RA + 'metadata/ra_bench_humanproof.csv', 'ra_rights': RA + 'metadata/real_rights_release.csv',
        'ra_readme': RA + 'README.md', 'ra_eval': RA + 'EVALUATION.md', 'ra_code': RA + 'scripts/evaluate_predictions.py',
        'ra_tree': 'https://api.github.com/repos/Shuo-Liang-0111/RA-Bench/git/trees/a979505a2703a8304fd69358b71b6988732db850?recursive=1',
        'ra_paper': 'https://arxiv.org/html/2608.14391v1', 'v2v_paper': 'https://arxiv.org/html/2606.05665v1',
        'synth_readme': SYNTH + 'README.md', 'synth_wan': SYNTH + 'src/generators/Wan2.1/GENERATION.md',
        'synth_code': SYNTH + 'src/generators/Wan2.1/generate_i2v.py',
        'synth_compress': SYNTH + 'src/generators/utils/make_compression_versions.py',
        'unic_readme': 'https://huggingface.co/datasets/KlingTeam/UNICBench/raw/' + UNIC_REV + '/README.md',
        'dvids_parent': 'https://www.dvidshub.net/video/892606/damage-plaza-housing-typhoon-khanun',
        'synth_revision': 'https://huggingface.co/api/datasets/SynthForensics/SynthForensics/revision/main?expand%5B%5D=sha&expand%5B%5D=gated',
    }
    for split in ('train', 'val'):
        urls['synth_' + split] = SYNTH + 'splits/' + split + '.json'
        urls['ff_' + split] = FF + split + '.json'
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {name: pool.submit(fetch, url) for name, url in urls.items()}
        ra_index = {name: pool.submit(pages, RA_HF + suffix + '?recursive=true&limit=1000')
                    for name, suffix in {'main': '/media/main', 'T1': '/media/lastmile/T1'}.items()}
        unic_futures = {track: pool.submit(pages, f'{UNIC}/{track}?recursive=true&limit=1000')
                        for track in ('Stylization', 'Propagation')}
        records, text = {}, {}
        for name, future in futures.items():
            records[name], text[name] = future.result()
        indexes = {name: future.result() for name, future in ra_index.items()}
        records['ra_index'] = {name: part[0] for name, part in indexes.items()}
        unic_indexes = {track: f.result() for track, f in unic_futures.items()}
        records['unic_index'] = {track: part[0] for track, part in unic_indexes.items()}
    index = None if any(v[1] is None for v in indexes.values()) else [r for v in indexes.values() for r in v[1]]
    result = audit_ra(text, index)
    result['self_check_RA_SCREEN']['csv_sha_equal'] = records['ra_last']['sha256'] == result['self_check_RA_SCREEN']['prior_csv_sha256']
    synth = {}
    for split in ('train', 'val'):
        if text['synth_' + split] and text['ff_' + split]:
            a = set(json.loads(text['synth_' + split]))
            b = {x for pair in json.loads(text['ff_' + split]) for x in pair}
            synth[split] = {'synth_ids': len(a), 'FFpp_ids': len(b), 'intersection': len(a & b),
                            'synth_only': len(a - b), 'FFpp_only': len(b - a)}
    # First sorted public FF++ train source, with fixed path grammar from author documentation.
    sample_id = min(json.loads(text['synth_train']))
    synth_revision = json.loads(text['synth_revision']) if text['synth_revision'] else {}
    rev = synth_revision.get('sha', 'main')
    hf_syn = f'https://huggingface.co/datasets/SynthForensics/SynthForensics/resolve/{rev}/'
    records['synth_sidecar_probe'], sidecar = fetch(hf_syn + f'I2V/metadata/wan2-1/{sample_id}_wan2-1_i2v.json')
    synth['sample_train_source'] = sample_id
    synth['sample_sidecar_keys'] = sorted(json.loads(sidecar)) if sidecar else None
    synth['index_sample'] = {}
    probe_dirs = {'image': 'I2V/i2v_frames', 'sidecar': 'I2V/metadata/wan2-1',
                  'raw': 'I2V/videos/raw/wan2-1'}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {k: pool.submit(fetch, f'{SYNTH_INDEX}{rev}/{d}?limit=10') for k, d in probe_dirs.items()}
        for key, future in futures.items():
            records['synth_index_' + key], body = future.result()
            synth['index_sample'][key] = [r['path'] for r in json.loads(body)
                                          if r['path'].rsplit('/', 1)[-1].startswith((sample_id + '.', sample_id + '_'))] if body else None
    quoted = {
        'ra_eval': r'canonical_reference|norm_clip_id|VP9|T0|T1',
        'ra_code': r'norm_clip_id|benchmark_role|canonical_reference|release_mode',
        'ra_readme': r'rights|attribution|HumanProof|reused',
        'synth_wan': r'input|reference.frame|81 at 16 fps|480p|sidecar',
        'synth_code': r'Image\.open|source_image|base_seed|save_video|json\.dump',
        'synth_compress': r'ffmpeg|libx264|yuv420p|scale|canonical|crf',
        'unic_readme': r'original\.avi|propagation\.png|anyv2v\.mp4|license',
    }
    evidence = {k: matches(text[k], pattern) for k, pattern in quoted.items()}
    for k, needles in {'ra_paper': ['first frame', 'encoding standardization.', 'T1 encodes each', 'native resolution', 'apply the same operations'],
                       'v2v_paper': ['41 / 41', 'input video', '81 curated source videos', 'data availability'],
                       'dvids_parent': ['Video ID:', 'VIRIN:', 'PUBLIC DOMAIN']}.items():
        cleaned = re.sub(r'<[^>]*>', ' ', text[k] or '')
        cleaned = re.sub(r'\s+', ' ', cleaned)
        evidence[k] = {n: [cleaned[max(0, m.start()-90):m.end()+115] for m in
                           list(re.finditer(re.escape(n), cleaned, re.I))[:4]] for n in needles}
        evidence[k]['release_candidate_hrefs'] = sorted(set(re.findall(
            r'href="(https?://(?:www\.)?(?:github\.com|huggingface\.co)[^"]*)"', text[k] or '')))
    evidence['ra_public_code_paths'] = [r['path'] for r in json.loads(text['ra_tree'])['tree']
                                        if r['type'] == 'blob' and r['path'].startswith('scripts/')] if text['ra_tree'] else None
    receipt = {'study': 'C public-metadata qualification v1',
        'protocol_sha256_at_freeze': '8caf383c526ac398286e77b6ca1ba8d7878e5525b0791589463c155194224d8e',
        'script_sha256': sha(Path(__file__).read_bytes()), 'media_downloaded': 0, 'sealed_access': False,
        'network': records, 'ra': result, 'synth': synth, 'synth_hf_revision': synth_revision,
        'unic': {track: audit_unic(part[1]) for track, part in unic_indexes.items()},
        'unic_revision': UNIC_REV,
        'evidence': evidence}
    print(json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
