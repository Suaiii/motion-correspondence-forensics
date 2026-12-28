"""One-shot dependent CPU stage. Wait for this exact training process, never restart training."""
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

from setup13 import LOCK, ROOT, check, lock_new, provenance, read, write


def status(dest,stage,**extra):
    state = dict(pid=os.getpid(),time=time.time(),stage=stage,**extra)
    write(ROOT/(dest.name+'.status.json'),state)
    print(state,flush=True)


def run(dest):
    src = provenance()
    queue = read(ROOT/'status.json')
    check((ROOT/'source.json').is_file() and not dest.exists(), 'missing training or output exists')
    if queue['stage'] not in ('complete','stopped'):
        # The queue owns an exclusive lock until the completion record is durable.
        # Wait in the kernel, releasing the shared lock immediately on acquisition.
        status(dest,'waiting_for_training',producer=queue['pid'],**src)
        with LOCK.open('rb') as producer:
            fcntl.flock(producer,fcntl.LOCK_SH)
    final = read(ROOT/'status.json')
    check(final['pid']==queue['pid'] and final['stage']=='complete','training incomplete, no evaluation')
    status(dest,'evaluation',**src)
    import evaluate
    evaluate.main(dest)
    status(dest,'rechecking',**src)
    import recheck
    recheck.main(dest)
    status(dest,'complete',**src)


if __name__=='__main__':
    destination = ROOT / sys.argv[1]
    check(destination.parent==ROOT and destination.name.startswith('eval'), 'evaluation directory')
    with lock_new(ROOT/'evaluate.lock'):
        try:
            run(destination)
        except BaseException as exc:
            status(destination,'stopped',reason=str(exc),trace=traceback.format_exc())
            raise
