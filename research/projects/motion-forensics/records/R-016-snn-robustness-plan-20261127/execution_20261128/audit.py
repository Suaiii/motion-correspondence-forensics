"""Local archived-data preflight, not an H1/H3 experiment."""
import collections, hashlib, json
from pathlib import Path
root = Path(__file__).resolve().parent
prior = root.parent.parent / 'R-015-idea-pilots-20261124'
files = ['p3_p7/selection24.json', 'check_20261127/p2_scalar_rows.json', 'check_20261127/p1_readout_rows.json']
data = [json.loads((prior / f).read_text()) for f in files]
selection, scalar, paired = data
checks = {
 'public_arms_24_each': sorted(collections.Counter(r['generator'] for r in selection).values()) == [24,24,24],
 'public_keys_unique': len({(r['generator'], r['video_id']) for r in selection}) == len(selection),
 'public_group_ids_present': all(r.get('split_group_id') for r in selection),
 'scalar_24_anchors_three_strengths': len(scalar)==72 and len({r['anchor'] for r in scalar})==24 and all(v=={'0.3','0.5','0.7'} for v in [{r['strength'] for r in scalar if r['anchor']==a} for a in {r['anchor'] for r in scalar}]),
 'paired_24_unique': len(paired)==24 and len({r['anchor'] for r in paired})==24,
 'anchor_sets_match': {r['anchor'] for r in scalar} == {r['anchor'] for r in paired},
}
report = {'scope':'archived metadata only; no video hashes rechecked; no scientific gate passed', 'checks':checks,'all_pass':all(checks.values()),'inputs':{f:hashlib.sha256((prior/f).read_bytes()).hexdigest() for f in files}}
(root/'audit_results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['all_pass'] else 1)
