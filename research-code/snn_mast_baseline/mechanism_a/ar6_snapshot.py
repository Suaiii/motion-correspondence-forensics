"""Make an A-R6 private snapshot from two verified commits. No server credentials."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

from ar6_core import (A, CFG, CODE, CONFIG, HERE, JOINT, OLD_RECEIPT, REF_FILE, check, digest, sha)


def git(*args):
    return subprocess.check_output(['git',*args],cwd=CODE)


def build():
    branch = git('branch','--show-current').decode().strip()
    head = git('rev-parse','HEAD').decode().strip()
    remote = git('ls-remote','--heads','origin',f'refs/heads/{branch}').decode().split()[0]
    check(branch == A['branch'] and head == remote,'remote branch ownership')
    check(not git('status','--porcelain'),'unclean worktree')
    git('merge-base','--is-ancestor',A['base'],head)
    git('merge-base','--is-ancestor',CFG['release'],'origin/master')
    check(git('rev-parse', CFG['release']+'^').decode().strip()==CFG['contract']['control_parent'],'control parent')
    sources = sorted(HERE.glob('ar6_*.py'))+[HERE/'test_ar6.py',HERE/'ar5_evidence.py',HERE/'ar5_recheck.py',
               HERE/'ar5_tables.py',CONFIG,CONFIG.with_name('AR6_PREREG_20261222.md'),OLD_RECEIPT,
               CODE/JOINT/'ROUND_TRANSFER_20261215.json',REF_FILE,REF_FILE.with_name('baseline.py'),
               REF_FILE.with_name('check_cloud.py'),REF_FILE.with_name('CLOUD_CHECK.json')]
    sha(OLD_RECEIPT,A['receipt_sha256'])
    for key in ('read_only','reference'):
        sha(CODE/JOINT/('ar5-b9/B4_D_REFERENCE.json' if key=='reference' else 'ROUND_TRANSFER_20261215.json'),
            CFG['contract']['inputs'][key+'_sha256'])
    control = [JOINT/'ar6-b10'/name for name in CFG['control_sha256']]
    for p in control:
        check(digest(git('show',CFG['release']+':'+str(p)))==CFG['control_sha256'][p.name],'control file')
    code = git('archive',head,*[str(p.relative_to(CODE)) for p in sources])
    release = git('archive', CFG['release'], *map(str,control))
    manifest = dict(commit=head,remote=remote,branch=branch,base=A['base'],release=CFG['release'],
                    code_sha256=digest(code),control_sha256=digest(release),config_sha256=sha(CONFIG))
    for data,commit in ((code,head),(release,CFG['release'])):
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            check(tar.pax_headers['comment']==commit,'git archive header')
            for f in tar:
                if f.isfile():
                    check(tar.extractfile(f).read()==git('show',commit+':'+f.name),f.name)
    return manifest,code,release


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bundle',action='store_true')
    manifest,code,control = build()
    if cli.parse_args().bundle:
        # Write the small bundle in the A-only folder, ignored by Git.
        bundle = HERE/('ar6-'+manifest['commit']+'.tar')
        with tarfile.open(bundle,'x') as out:
            for name,data in [('code.tar',code),('control.tar',control),('manifest.json',json.dumps(manifest).encode())]:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                out.addfile(item,io.BytesIO(data))
        print(sha(bundle))
    print(json.dumps(manifest,indent=2))
