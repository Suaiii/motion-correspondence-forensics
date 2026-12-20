"""Recover the B5 verifier and export in an isolated directory without rescoring."""

from pathlib import Path
import subprocess
import sys
from time import perf_counter

from b3_data import report
from b5_data import cells, context, cell_name
from b5_queue import accepted, exports
from b5_verify import main as verify
from readout import read_json, require, sha


def main(root, destination):
    cfg,key = context(root)
    require(destination.resolve() == root.with_name('b5_transfer_diagnosis_v4').resolve(),
            'Unexpected verification recovery destination')
    prior_exit = read_json(root/'queue-exit.json')
    require(prior_exit['exit_code'] == 1 and 'verified failed' in prior_exit['error']
            and (root/'cpu.json').is_file() and (root/'paths.json').is_file(), 'Source stage is incomplete')
    snapshot = sha(destination/'snapshot.tgz')
    require(snapshot == (destination/'snapshot.sha256').read_text().split()[0], 'Verifier snapshot identity')
    subprocess.run(['sha256sum','--quiet','-c',str(destination/'sources.sha256')], check=True)
    subprocess.run(['sha256sum','--quiet','-c',str(root/'sources.sha256')], check=True)
    models = {}
    for cell in cells(cfg,('D',)):
        receipt = accepted(root,cfg,key,cell)
        require(receipt is not None, f'Missing frozen replay: {cell}')
        models[cell_name(cell)] = receipt
    provenance = dict(verification_commit=(destination/'commit').read_text().strip(),
        verification_snapshot_sha256=snapshot, verification_script_sha256=sha(Path(__file__).with_name('b5_verify.py')))
    verify(root,destination,provenance)
    exports(root,cfg,key,models,destination)


if __name__ == '__main__':
    source, target = map(Path, sys.argv[1:])
    began = perf_counter()
    exit_path = target/'finalize-exit.json'
    require(not exit_path.exists(), 'Verification recovery already has a terminal receipt')
    try:
        main(source,target)
    except BaseException as error:
        report(exit_path,dict(exit_code=1,error=repr(error),seconds=perf_counter()-began))
        raise
    report(exit_path,dict(exit_code=0,seconds=perf_counter()-began))
