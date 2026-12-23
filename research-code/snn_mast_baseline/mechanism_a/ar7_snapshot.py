"""Make an A-R7 private snapshot from two verified commits. No server credentials."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

from ar7_core import (A, CFG, CODE, CONFIG, HERE, JOINT, PREV_RECEIPT, REF_FILE, check, digest, sha)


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
    deps = ['ar5_evidence', 'ar5_recheck', 'ar5_tables', 'ar6_core', 'ar6_audit', 'ar6_stats',
            'ar6_verify', 'ar6_replay']
    sources = sorted(HERE.glob('ar7_*.py')) + [HERE/(name+'.py') for name in deps] + [
        HERE/'test_ar7.py', CONFIG, CONFIG.with_name('AR7_PREREG_20261223.md'),
        CONFIG.with_name('AR6_CONFIG_20261222.json'), CONFIG.with_name('AR5_RECEIPT_20261222.json'),
        PREV_RECEIPT, CODE/JOINT/'ROUND_TRANSFER_20261215.json', REF_FILE, REF_FILE.with_name('baseline.py'),
        REF_FILE.with_name('check_cloud.py'), REF_FILE.with_name('CLOUD_CHECK.json')]
    sha(PREV_RECEIPT,A['receipt_sha256'])
    check(digest(git('show', A['base']+':'+str(PREV_RECEIPT.relative_to(CODE))))==A['receipt_sha256'],'A-R6 base')
    control = [JOINT/name for name in CFG['control_sha256']]
    for p in control:
        check(digest(git('show',CFG['release']+':'+str(p)))==CFG['control_sha256'][str(p.relative_to(JOINT))],'control file')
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
        bundle = HERE/('ar7-'+manifest['commit']+'.tar')
        with tarfile.open(bundle,'x') as out:
            for name,data in [('code.tar',code),('control.tar',control),('manifest.json',json.dumps(manifest).encode())]:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                out.addfile(item,io.BytesIO(data))
        print(sha(bundle))
    print(json.dumps(manifest,indent=2))
