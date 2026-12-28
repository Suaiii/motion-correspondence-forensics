#!/usr/bin/env python3
"""CPU-only audit of existing decisions. Never substitute margins for missing scores."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import tarfile
from time import perf_counter

from evidence import CFG, DOC, HERE, ROOT, N, SEEDS, SHARED, Evidence, require, sha
import margins


def encoded(data):
    return (json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def csv_bytes(rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    f = io.StringIO(newline='')
    writer = csv.DictWriter(f, fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def snapshot(ev):
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(HERE.glob('*.py'))}
    files = {**ev.files,**sources}
    if (ROOT/'.git').exists():
        def git(*args):
            return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()
        require(not git('status','--porcelain','--',*files),'uncommitted inputs or code')
        commit = git('log','-1','--format=%H','--',*files)
    else:
        with tarfile.open(ROOT.parent/'code.tar') as arc:
            commit = arc.pax_headers['comment']
            for path in files:
                require(arc.extractfile(path).read()==(ROOT/path).read_bytes(),path)
    require(re.fullmatch('[a-f0-9]{40}',commit), 'snapshot identity')
    return commit,sources


def package(path,ev,commit,code):
    # The snapshot contains only the diagnostic and its archived reference tables.
    with path.open('xb') as f:
        subprocess.run(['git','archive','--format=tar',commit,'--',*code,*ev.files],
                       cwd=ROOT,stdout=f,check=True)
    print(commit,sha(path),path)


def crosscheck(tables,pre):
    idx = {(x['arm'],x['train'],x['target'],x['event']):x for x in tables['concentration']}
    for r in pre['event_bounds']:
        observed = idx[r['arm'],r['train'],r['target'],r['event']]
        require(r['total']==observed['events'], 'reference count')
        for k,m in [('affected','any'),('common','all'),('repeat','repeat'),('majority','majority')]:
            require(r[m+'_min']<=observed[k]<=r[m+'_max'],(k,r))
        for t in CFG['top']:
            c = f'top{t}_pct'
            require(r[c+'_min']-1e-10<=observed[c]<=r[c+'_max']+1e-10,c)
    for r in pre['transfer_bounds']:
        key = (r['arm'],r['train'],r['target'])
        for item,field in [('cross_only_'+r['view'],'cross_only'),('new_cross_only','added_only'),('new_cross_strict','strict_added_only')]:
            if r[field+'_min'] is not None:
                require(r[field+'_min']<=idx[key+(item,)]['events']<=r[field+'_max'],field)
    groups = {(r['arm'],r['target'],r['event'],r['metric']):r['count']
              for r in tables['proportions'] if r['scope']=='class'}
    for r in pre['class_bounds']:
        require(r['count_min']<=groups[r['arm'],r['target'],r['event'],r['category']]<=r['count_max'],r)
    for r in pre['upc_totals']:
        for strat in ('other_seeds_crf32','other_seeds_added'):
            part = [z for z in tables['upc_strata'] if z['stratification']==strat and
                    all(z[k]==r[k] for k in ('arm','train','before','after'))]
            for role,bad,good in [('real','fp_added','fp_corrected'),('held','held_lost','held_found')]:
                rows = [z for z in part if z['role']==role]
                require(sum(x['decisions'] for x in rows)==N*len(SHARED) and
                        sum(x['added'] for x in rows)==r[bad] and sum(x['corrected'] for x in rows)==r[good], 'U/P/C strata')
            require(sum(x['net_saved'] for x in part)==r['net_saved'],'U/P/C sign')


def execute(mode,ev,commit,code,project,out,verify):
    started = perf_counter()
    pre = margins.tables(ev)
    tables = pre.copy()
    receipt = dict(run=CFG['run']+'_'+mode,commit=commit,mode=mode,base=CFG['base'],
        training=False,inference=False,device='cpu',n_ancestors=N,models=56,seeds=SEEDS,
        source_runs=ev.roots,source_commits=dict(b4=ev.b4['training_commit'],ar2=ev.r2['execution_commit'],
            ar7=ev.r7['manifest']['commit'],retention=ev.ret['commit'],verified=ev.ret['verification_snapshot']['commit']),
        archived_margins=len(ev.errors),missing_crf32_fp_margins=44,
        inputs=ev.files,code=code,tables={},score_inputs={},status='margins_only',
        per_clip_verified=False,bootstrap_draws=0,threshold='score > original real rank 21 of 400')
    if verify:
        previous = json.loads((out/'receipt.json').read_text())
    else:
        out.mkdir(parents=True,exist_ok=False)
    if mode=='scores':
        import numpy as np
        import clusters
        from read_scores import Scores
        reader = Scores(project,ev)
        try:
            err,upc = reader.load()
            results = clusters.analyze(err,upc,clusters.Resample())
            crosscheck(results,pre)
        except Exception as exc:
            if not verify:
                receipt.update(status='stopped',reason=str(exc),score_inputs=reader.files)
                (out/'stop.json').write_bytes(encoded(receipt))
            raise
        tables.update(results,model_hashes=reader.endpoints)
        # Never export this file to Git. Decisions, not scores or feature maps.
        cache = out/'ancestor_votes.npz'
        arrays = dict(ancestors=np.asarray(reader.ancestors,dtype=str),rows=reader.dev[reader.ix],
                      seeds=np.asarray(SEEDS),errors=err,upc_errors=upc)
        if verify:
            with np.load(cache,allow_pickle=False) as old:
                require(set(old.files)==set(arrays) and all(np.array_equal(old[k],v) for k,v in arrays.items()), 'vote archive')
        else:
            np.savez_compressed(cache,**arrays)
        receipt.update(status='scores_verified',per_clip_verified=True,score_inputs=reader.files,
                       votes_sha256=sha(cache),numpy=np.__version__,bootstrap_draws=CFG['bootstrap']['draws'],
                       missing_crf32_fp_margins=0,ar7_t0_chunks=reader.chunk_count,shared_endpoints=12)
    for name,rows in tables.items():
        payload = csv_bytes(rows)
        path = out/(name+'.csv')
        if verify:
            require(path.read_bytes()==payload,'recount mismatch '+name)
        else:
            path.write_bytes(payload)
        receipt['tables'][name] = dict(rows=len(rows),sha256=sha(path))
    if verify:
        stable = json.loads(encoded(receipt))
        require(all(previous.get(k)==v for k,v in stable.items()),'receipt identity')
    else:
        receipt.update(python=platform.python_version(),ended_utc=datetime.now(timezone.utc).isoformat(),
                       seconds=round(perf_counter()-started,6))
        (out/'receipt.json').write_bytes(encoded(receipt))
    print(json.dumps(dict(status=receipt['status'],run=receipt['run'],commit=commit,tables=len(tables),
                          verify=verify,receipt_sha256=sha(out/'receipt.json'))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('margins','scores','package'))
    p.add_argument('--project',type=Path,default=Path(CFG['project']))
    p.add_argument('--out',type=Path,help='New directory, existing one for --verify, or new code.tar for package')
    p.add_argument('--verify',action='store_true',help='Recount and compare without any writes')
    args = p.parse_args()
    ev = Evidence()
    commit,code = snapshot(ev)
    if args.mode=='package':
        require(args.out and not args.verify,'specify a new archive filename')
        return package(args.out,ev,commit,code)
    if args.mode=='scores':
        require(args.out is not None, 'choose a new, private output directory on the score host')
        for run in ev.roots.values():
            prior = (args.project/run).resolve()
            require(prior not in (args.out.resolve(),*args.out.resolve().parents), 'read-only input directory')
    execute(args.mode,ev,commit,code,args.project,args.out or DOC/'margins',args.verify)


if __name__=='__main__':
    main()
