"""Emit a git archive of the P1 source and runtime contracts, without data or credentials."""
import subprocess
import sys
from pathlib import Path


def archive(commit):
    repo = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=repo)

    root = 'research-code/snn_mast_baseline/'
    docs = 'research/records/'
    match = docs+'2026-12-26-snn-event-match/'
    selected = [root+k for k in ('event_a/common.py','model.py','event_c/contract.py')]
    selected += [docs+'2026-12-25-snn-event-coding/'+k for k in (
        'run.json', 'PLAN.md', 'a/config.json', 'a/PROTOCOL.md', 'c/config.json')]
    selected += [docs+'2026-12-26-snn-'+batch+'/'+k for batch in ('channel-swap','event-split')
                 for k in ('PLAN.md','run.json')]
    selected += [docs+'2026-12-26-snn-event-split/a/PROTOCOL.md']
    selected += [docs+'2026-12-26-snn-event-next/p1/'+k for k in ('PLAN.md','run.json')]
    audit = docs+'2026-12-26-snn-event-next/p1/COMMON.md'
    if git('ls-tree', '--name-only', commit, audit).strip():
        selected.append(audit)
    selected += [f for f in git('ls-tree', '-r', '--name-only', commit, match, root+'event_control').decode().splitlines()
                 if f.startswith(root) and f.endswith('.py') or
                 f.startswith(match) and '/' not in f[len(match):] and f.endswith(('.json','PLAN.md'))]
    return git('archive', '--format=tar', commit, '--', *sorted(selected))


if __name__ == '__main__':
    sys.stdout.buffer.write(archive(sys.argv[1]))
