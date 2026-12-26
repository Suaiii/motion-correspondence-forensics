"""P0 inventory and common-support audit, without opening score archives."""
import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def write(p, value):
    text = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n'
    with p.open('x') as f:
        f.write(text)
    return digest(p)


class Inputs:
    def __init__(self):
        ap = argparse.ArgumentParser()
        ap.add_argument('--project', type=Path, default=Path('/root/autodl-tmp/cvpr27'))
        ap.add_argument('--spec', type=Path, required=True)
        ap.add_argument('--commit', required=True)
        ap.add_argument('--name', required=True)
        self.args = a = ap.parse_args()
        self.cfg = cfg = read(a.spec/'run.json')
        self.project = a.project
        self.runs = a.project/'runs'
        self.data = self.runs/cfg['materials']/'data'
        self.prev = self.runs/cfg['scores']
        self.out = self.runs/cfg['run']/a.name
        check(re.fullmatch('[a-z0-9_]+', a.name) and re.fullmatch('[a-f0-9]{40}', a.commit), 'execution id')
        check(shutil.disk_usage(a.project).free >= 15*(1 << 30), 'free space')
        self.seals = {}
        self.out.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(2)

    def seal(self, p, key=None):
        h = digest(p)
        if key:
            check(self.cfg['seals'][key] == h, key+' changed')
        self.seals[str(p.relative_to(self.project))] = h
        return p

    def finish(self, files, **kw):
        return write(self.out/'receipt.json', dict(verified=True, protocol='a922481',
            commit=self.args.commit, run=self.cfg['run'], name=self.args.name,
            plan=digest(self.args.spec/'PLAN.md'), config=digest(self.args.spec/'run.json'),
            script=digest(Path(__file__)), files=files, inputs=self.seals,
            free=shutil.disk_usage(self.project).free, numpy=np.__version__, torch=torch.__version__, **kw))


def reserve(io):
    """Only disclosed development manifests; no raw media, protected splits or candidate predictions."""
    d = io.project/'data'
    inventory = {}
    for variant in ('v1', 'v2'):
        row = read(io.seal(d/('hdvg_prefix100_'+variant)/'summary.json'))
        inventory['hdvg_'+variant] = {k:row[k] for k in ('recovered','unique_origin_candidates',
            'licence_accepted','ancestry_verified','formal_training_released')}
    pair = d/'releases/jian-0/GenVidBench/GenVidBench/Pair1'
    inventory['pair1_archives'] = sorted(p.name for p in pair.glob('*.rar'))
    inventory['ivyfake_named_development_entries'] = sum('ivyfake' in p.name.lower()
        for base in (d, io.runs, d/'video_evidence_v1/external_datasets', d/'video_evidence_expansion_20261008/sources')
        for p in base.iterdir())
    inv = d/'video_evidence_v1/summary.json'
    inventory['video_evidence_v1'] = {k:v for k,v in read(io.seal(inv)).items()
                                       if k in ('packages','formal_gate','scope')}
    ag = read(io.seal(d/'dev_test/aigvdbench/RECEIPT.json'))
    inventory['aigvd_dev'] = {k:ag[k] for k in ('candidate_rows','candidate_unique_sources','expected_files')}
    old = io.runs/'r016_temporal_20261210/real_cal_openvid_manifest_v2'
    used = list(lines(io.seal(old/'calibration_manifest.jsonl')))
    check(digest(old/'calibration_manifest.jsonl') == read(io.seal(old/'calibration_manifest_receipt.json'))['manifest_sha256'], 'openvid parent')
    seen = {x['expected_sha256'] for x in used}
    op = d/'video_evidence_expansion_20261008/range_subset_v1'
    status = read(io.seal(op/'receipt.recovered.json'))
    manifest = io.seal(op/'manifest.recovered.jsonl')
    check(digest(manifest) == status['manifest_sha256'], 'OpenVid manifest')
    rows = [x for x in lines(manifest) if x['status']=='qc_pass']
    counts = Counter(x['cell'] for x in rows)
    true = [x for x in rows if x['cell']=='OpenVidHD']
    inventory['range_pool'] = dict(qc=counts, previously_calibrated=sum(x['sha256'] in seen for x in true),
        remainder_upper_bound=sum(x['sha256'] not in seen for x in true),
        independent_review=status['formal_independent_review'], provenance=Counter(x['ancestor_status'] for x in rows),
        origin_keys=Counter(x['cell'] for x in rows if x['source_video_id_candidate']),
        purpose=Counter(x['intended_role'] for x in rows))
    inventory['registered_eligibility'] = dict(new_calibration=0, new_evaluation=0, approved=False,
        scope='active development rosters only; unknown exposure, missing identity or missing clearance do not qualify')
    return inventory


def cohort(io):
    prior = io.seal(io.runs/'r016_training_20261201/n3/manifest.jsonl', 'n3')
    doc = io.seal(io.project/'data/genvideo_n3_20261201/upstream/k400_train_annotations.csv', 'k400')
    with doc.open() as f:
        segments = {(x['youtube_id'],int(x['time_start']),int(x['time_end']))
                    for x in csv.DictReader(f) if x['split']=='train'}
    upstream = {x[0] for x in segments}
    events = list(lines(io.seal(io.data/'cohort.jsonl', 'cohort')))
    by_id = {x['sample_id']:x for x in events}
    check(len(by_id)==len(events)==len(set(x['ancestor_id'] for x in events))==23557,'distinct ids')
    admission = {r['sample_id']:r for r in lines(io.seal(io.data/'survey/admission.jsonl','admission'))}
    g = lambda x: x['generator'] or x['real_source']
    exposure = defaultdict(Counter)
    seen_ids = set()
    upstream_ids = defaultdict(set)
    for row in lines(prior):
        i = row['sample_id']
        check(i not in seen_ids, 'manifest duplicate')
        seen_ids.add(i)
        counts = exposure[g(row)]
        counts['old_roster'] += 1
        if i not in admission:
            continue
        ent = admission[i]
        check(ent['expected_sha256']==row['expected_sha256'] and ent['label']==row['label'] and g(ent)==g(row), 'prior join')
        counts[ent['split']] += 1
        if ent['content_excluded']:
            counts['quarantined'] += 1
        if ent['reject']:
            counts['invalid'] += 1
        if i not in by_id and not ent['reject'] and not ent['content_excluded']:
            counts['valid_outside_new_run_but_old_roster'] += 1
        if g(row) == io.cfg['real']:
            found = set(re.findall(r'(?:^|/)([a-zA-Z0-9_-]{11})[_-]([0-9]{6})[_-]([0-9]{6})(?=[^0-9]|$)', '/'+str(row)))
            check(len(found)==1, 'youtube identity')
            vid, lo, hi = found.pop()
            upstream_ids[ent['split']].add(vid)
            counts[ent['split']+'_k400_id'] += int(vid in upstream)
            counts[ent['split']+'_k400_segment'] += int((vid,int(lo),int(hi)) in segments)
        if i in by_id:
            check(ent==by_id[i] and i==ent['ancestor_id'] and not ent['content_excluded'] and not ent['reject'], 'admission')
    check(set(by_id)<=set(admission)<=seen_ids and len(seen_ids)==38044, 'old roster')
    overlap = {k+'__'+l:len(r & t) for k,r in upstream_ids.items() for l,t in upstream_ids.items() if k<l}
    check(not any(overlap.values()), 'repeated K400')
    survey = {}
    for part in ('pilot','full'):
        for x in lines(io.seal(io.data/'survey'/(part+'.jsonl'),part)):
            i = x['sample_id']
            if i not in by_id:
                continue
            row = by_id[i]
            check(i not in survey and x['expected_sha256']==row['expected_sha256'] and not x['reject'] and
                  x['pts']==row['native_pts'] and x['ordinals']==row['ordinals'] and x['rgb_sha256']==row['rgb_sha256'],'survey join')
            ts = list(map(Fraction, x['pts']))
            check(len(ts)==8 and all(a<b for a,b in zip(ts,ts[1:])) and
                  max(abs(t-ts[0]-Fraction(k,8)) for k,t in enumerate(ts))<=Fraction(1,16), 'pts')
            survey[i] = {k:x[k] for k in ('width','height','fps','codec','pix_fmt')}
    record = torch.load(io.seal(io.data/'clean.pt','clean'), weights_only=True, mmap=True, map_location='cpu')
    changes, chosen = [], []
    for r in record['rows']:
        i = r['sample_id']
        check(all(by_id[i][k]==r[k] for k in ('ancestor_id','expected_sha256','native_pts','label','generator','real_source','split')), 'cache join')
        if r['split']=='train' and not r['label']:
            changes.append(r['mean_motion'])
        if r['split']=='development_test' and g(r) in io.cfg['source_names']+[io.cfg['real']]:
            chosen.append(dict(id=i, name=g(r), motion=r['mean_motion'], **survey[i]))
    check(len(changes)==6000 and len(chosen)==8876 and len({x['sample_id'] for x in record['rows']})==len(by_id)==len(survey),'population')
    edges = np.quantile(changes, np.arange(1,10)/10)
    check(np.all(np.diff(edges)>0), 'deciles')
    for x in chosen:
        x['bin'] = int(np.searchsorted(edges,x['motion']))
    return sorted(chosen, key=lambda x:x['id']), dict(old_exposure=exposure, k400_cross_split_ids=overlap,
        n3_n=len(seen_ids), verified_native_pts=len(survey), edges=edges.tolist(), k400_train_segments=len(segments))


def group(x,cfg,level):
    fps = Fraction(x['fps'])
    w,h = x['width'],x['height']
    if level=='unconditional':
        return ()
    if level=='motion':
        return (x['bin'],)
    fmt = (x['codec'],x['pix_fmt'])
    if level=='coarse_motion':
        return fmt+(int(np.searchsorted(cfg['short_edge'], min(w,h),side='right')),
                    int(np.searchsorted(cfg['aspect_ratio'], w/h,side='right')),
                    int(fps+Fraction(1,2)), x['bin'])
    check(level in ('strict','strict_motion'), 'level')
    return fmt+(w,h,fps)+((x['bin'],) if level=='strict_motion' else ())


def ess(x):
    return float(x.sum()**2 / (x@x)) if x.sum() else None


def support(rows,cfg,level,subset=None):
    grouped = defaultdict(lambda:defaultdict(list))
    for i,x in enumerate(rows):
        grouped[x['name']][group(x,cfg,level)].append(i)
    real = grouped[cfg['real']]
    nr = sum(map(len,real.values()))
    wr, wf = np.zeros((2,len(rows)))
    out, pools = {}, {}
    for name in cfg['source_names'] if subset is None else subset:
        fake = grouped[name]
        cells = [(np.array(real[k]),np.array(fake[k])) for k in sorted(real.keys() & fake.keys())]
        total = sum(map(len,fake.values()))
        mass = sum(min(len(r),len(f)) for r,f in cells)
        nrt = sum(len(r) for r,_ in cells)
        nft = sum(len(f) for _,f in cells)
        weights = np.zeros_like(wr)
        fweights = np.zeros_like(wr)
        for r,f in cells:
            m = min(len(r),len(f))/mass
            weights[r] = m/len(r)
            fweights[f] = m/len(f)
        out[name] = dict(cells=len(cells), mass=mass, real_total=nr, fake_total=total, real_matched=nrt,
            fake_matched=nft, real_coverage=nrt/nr, fake_coverage=nft/total, real_ess=ess(weights), fake_ess=ess(fweights),
            singleton_mass=sum(1 for r,f in cells if min(len(r),len(f))==1), included=mass>=cfg['min_mass'])
        if mass>=cfg['min_mass']:
            pools[name] = [(r,f,min(len(r),len(f))/mass) for r,f in cells]
            wr += weights
            wf += fweights
    check(np.isclose(wr.sum(),len(pools)) and np.isclose(wf.sum(),len(pools)) and not (wr@wf),'matched weights')
    return dict(sources=out, estimable_sources=list(pools), real_n=int((wr>0).sum()), fake_n=int((wf>0).sum()),
                real_ess=ess(wr), fake_ess=ess(wf), uncertainty=len(pools)>=cfg['min_sources'] and ess(wr)>=cfg['min_real_ess']),pools


def main():
    io = Inputs()
    inv = reserve(io)
    rows, history = cohort(io)
    reports = {k:support(rows,io.cfg,k)[0] for k in io.cfg['levels']}
    a = write(io.out/'inventory.json',dict(inventory=inv, **history))
    b = write(io.out/'support.json',reports)
    c = write(io.out/'subjects.json',rows)
    print(io.finish({'inventory':a,'support':b,'subjects':c}, exposure='existing development only', scores_read=False))
    print(json.dumps({k:[len(v['estimable_sources']),v['real_n'],v['fake_n'],v['real_ess']] for k,v in reports.items()}))


if __name__ == '__main__':
    main()
