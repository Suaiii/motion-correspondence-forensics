"""Entry point for one self-contained GPU job. Launch under the project venv with -B -u."""
import os
import time
import traceback
import torch

from setup13 import DATA, ROOT, LOCK, check, free, lock_new, pin, provenance, read, write
import build_inputs
import checks
from engine import configure
from training import run


def main():
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','deterministic cuBLAS')
    check(torch.cuda.is_available(),'no CUDA')
    src = provenance()
    free(ROOT)
    pin(ROOT/'source.json',src)
    if not (DATA/'receipt.json').is_file():
        status('inputs')
        build_inputs.main()
    torch.cuda.empty_cache()
    configure()
    status('checks_and_training')
    synthetic = checks.verify()
    pin(ROOT/'synthetic.json',synthetic)
    run(src,synthetic)
    status('complete')


def status(stage, **extra):
    state = dict(pid=os.getpid(),stage=stage,time=time.time(),**extra)
    print(state,flush=True)
    write(ROOT/'status.json',state)


if __name__=='__main__':
    with lock_new(LOCK):
        try:
            main()
        except BaseException as exc:
            status('stopped',reason=str(exc),trace=traceback.format_exc())
            raise
