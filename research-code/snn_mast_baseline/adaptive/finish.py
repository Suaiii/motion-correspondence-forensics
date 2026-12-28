"""One-shot dependent CPU stage. Wait for this exact training process, never restart training."""
import os
from pathlib import Path
import select
import sys
import time
import traceback

from setup13 import ROOT, check, lock_new, provenance, read, write


def status(dest,stage,**extra):
    state = dict(pid=os.getpid(),time=time.time(),stage=stage,**extra)
    write(ROOT/(dest.name+'.status.json'),state)
    print(state,flush=True)


def run(dest):
    src = provenance()
    queue = read(ROOT/'status.json')
    check((ROOT/'source.json').is_file() and not dest.exists(), 'missing training or output exists')
    if queue['stage'] not in ('complete','stopped'):
        # pidfd refers to the current process only. No lock or device held while waiting.
        try:
            fd = os.pidfd_open(queue['pid'])
        except ProcessLookupError:
            check(read(ROOT/'status.json')['stage']=='complete', 'producer exited without a completion record')
        else:
            try:
                check(b'queue13.py' in Path(f"/proc/{queue['pid']}/cmdline").read_bytes(), 'unexpected PID')
                status(dest,'waiting_for_training',producer=queue['pid'],**src)
                poll = select.poll()
                poll.register(fd,select.POLLIN)
                poll.poll()
            finally:
                os.close(fd)
    check(read(ROOT/'status.json')['stage']=='complete','training incomplete, no evaluation')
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
