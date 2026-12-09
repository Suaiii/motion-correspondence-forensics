"""Download public final payloads without decoding; seal after SHA validation."""
import json, os
from pathlib import Path
from download_public import download, ROOT, RUN, stamp

for short, repo, target in [
    ('KIVI-Generated-Videos', 'wcxhimself/KIVI-Generated-Videos', 'kivi'),
    ('Open-Seedance-2.0-Videos', 'HelioAI/Open-Seedance-2.0-Videos', 'open_seedance2'),
]:
    inventory = json.loads((RUN / (short + '_inventory.json')).read_text())
    files = [f['path'] for f in inventory['files']
             if f['path'].lower().endswith('.mp4') or f['path'] in ['README.md', '.gitattributes']]
    out = ROOT / 'data/final_sealed' / target
    try:
        if (out/'SEAL_RECEIPT.json').exists() and not (out/'SEAL_RECEIPT.json').stat().st_mode&0o222:
            print('ALREADY_SEALED',target,flush=True)
            continue
        download(repo, str(out.relative_to(ROOT)), names=files, kind='dataset',revision=inventory['revision'])
        receipt = json.loads((out / 'RECEIPT.json').read_text())
        assert receipt['revision'] == inventory['revision'], 'Revision changed; do not seal'
        videos = [f for f in receipt['files'] if f['path'].lower().endswith('.mp4')]
        note = {'sealed_at': stamp(), 'executor': 'Codex G2 preparation',
                'video_files': len(videos), 'payload_files': len(receipt['files']),
                'payload_bytes': sum(f['size'] for f in receipt['files']),
                'inspection': 'File names, sizes and SHA256 only; no decoding or model inference',
                'training_source_overlap': 'not established: no comparable native source IDs',
                'real_controls': 'DF26 unavailable pending user authorization',
                'source_grouping': ('108 originals + 108 compressed derivatives; 54 shared prompts across two generators'
                                    if target == 'kivi' else 'Repository filenames do not establish independent provenance'),
                'archive_policy': 'KIVI archives omitted: README describes overlapping final outputs plus intermediate artifacts'}
        (out / 'SEAL_RECEIPT.json').write_text(json.dumps(note, indent=2))
        for p in [*out.rglob('*'), out]:
            if not p.is_symlink(): p.chmod(p.stat().st_mode & ~0o222)
        with (out.parent / 'SEAL_LOG.md').open('a') as f:
            f.write(f"\n- {note['sealed_at']} | Codex | {target} | {len(videos)} video files | "
                    f"{len(receipt['files'])} payload files | {note['payload_bytes']} bytes | "
                    "SHA256 verified; read-only; source-ID overlap unknown, not zero; DF26 real controls pending.\n")
        print('SEALED', target, json.dumps(note), flush=True)
    except Exception as e:
        print('FAILED_FINAL', target, type(e).__name__, str(e)[:500], flush=True)
