"""Check existing acquisition records for real-to-generated export binding."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('catalog',type=Path); p.add_argument('origin_audit',type=Path)
    p.add_argument('acquisition_receipt',type=Path); p.add_argument('output',type=Path); p.add_argument('commit')
    a=p.parse_args(); rows=[json.loads(line) for line in a.catalog.open()]
    upstream=json.loads(a.origin_audit.read_text()); acquisition=json.loads(a.acquisition_receipt.read_text())
    if len(rows)!=acquisition['rows_reconciled'] or {r['split'] for r in rows}!={'external_candidate'}:
        raise ValueError('Unexpected catalog scope or size')
    real=[r for r in rows if r['label']=='real']; marked={r['source_video_id_candidate'] for r in real if r['source_video_id_candidate']}
    gen={}
    for name in sorted({r['generator'] for r in rows if r['label']=='fake'}):
        v=[r for r in rows if r['generator']==name and r['label']=='fake']
        known=[r['source_video_id_candidate'] for r in v if r['source_video_id_candidate']]
        gen[name]=dict(listed=len(v),qc_counts=Counter(r['status'] for r in v),
                       generated_source_id_present=len(known),candidate_id_matches_real=sum(x in marked for x in known),
                       strict_pairs_admitted=0)
    receipt=dict(code_commit=a.commit,catalog_sha256=digest(a.catalog),origin_audit_sha256=digest(a.origin_audit),
        acquisition_receipt_sha256=digest(a.acquisition_receipt),real=dict(listed=len(real),qc_counts=Counter(r['status'] for r in real),
        candidate_ids=len(marked),possible_upstream_train_id_overlap=upstream['selected_real_origins_also_in_upstream_train'],
        possible_upstream_validation_id_overlap=upstream['selected_real_origins_also_in_upstream_val']),
        by_generator=gen,opened_media=False,strict_pairs_admitted=0,
        caveat='Archive and official split filename IDs are not independently verified source identity or encoding history.')
    with a.output.open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False); f.write('\n')


if __name__=='__main__': main()
