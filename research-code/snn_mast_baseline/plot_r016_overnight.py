"""Make the registered R-016 convergence and independent perturbation plots."""
import argparse
from pathlib import Path

import numpy as np

from p08_overnight import read


ARMS = {'i1d1': ('Discrete SNN', '#006d77'), 'i1d0': ('Continuous', '#ae4b36')}
STEPS = [918, 3060]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clean',type=Path);p.add_argument('micro',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clean=read(a.clean); micro=read(a.micro) if a.micro.is_file() else {}
    seeds=clean['paired_seeds']
    if not seeds:raise ValueError('No completed paired trajectories to plot')
    fig,ax=plt.subplots(1,3,figsize=(10.5,3.6),layout='constrained')
    for arm,(label,color) in ARMS.items():
        traj=[]
        for seed in seeds:
            row=clean['matrix'][str(seed)][arm]['checkpoints']['3060']['history']
            x=np.array([r['update'] for r in row]);y=np.array([r['loss'] for r in row]);traj.append(y)
            ax[0].plot(x,y,alpha=.14,color=color,lw=.6)
        ax[0].plot(x,np.mean(traj,axis=0),label=label,color=color,lw=1.6)
        for panel,summary,metric,coef in [(ax[1],clean,'auroc_macro',1),(ax[2],micro,'0.05/phase_0.125/net',100)]:
            if not summary.get('estimates'):continue
            rows=[summary['estimates'][str(u)][metric][arm] for u in STEPS]
            center=np.array([r['point'] for r in rows])*coef
            lo,hi=np.array([r['seed_and_ancestor_ci95'] for r in rows]).T*coef
            panel.plot(STEPS,center,color=color,marker='o')
            panel.vlines(STEPS,lo,hi,color=color,alpha=.8)
    for u in STEPS: ax[0].axvline(u,ls=':',lw=1,color='#667077')
    ax[0].set(ylabel='Binary cross entropy',xlabel='Optimizer updates',title='Training loss'); ax[0].legend(frameon=False,fontsize=8)
    ax[1].set(title='Clean development AUROC',xticks=STEPS,xlabel='Optimizer updates',ylabel='Macro AUROC')
    ax[2].set(title='Phase perturbation at 5% FPR target',xticks=STEPS,xlabel='Optimizer updates',ylabel='Net error change (pp)')
    ax[2].axhline(0,color='#667077',lw=.8,ls=':')
    if not micro.get('estimates'):
        ax[2].text(.5,.48,'Independent perturbation result unavailable',ha='center',va='center',wrap=True,transform=ax[2].transAxes)
    for p in ax: p.spines[['top','right']].set_visible(False)
    fig.suptitle(f'R-016 paired long training • {len(seeds)}/14 complete pairs')
    fig.savefig(a.output,dpi=180);plt.close(fig)


if __name__=='__main__':main()
