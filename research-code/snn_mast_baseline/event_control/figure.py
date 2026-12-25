"""Draw an aggregate-only development figure from the sealed score files, no media."""
import os
import sys
import tempfile
from pathlib import Path
from material import ROOT, check, read, sha, snapshot, free, pin
from paired import MODELS, SEEDS


def plot(stage):
    free(ROOT)
    version=snapshot()
    early=stage=='plotpilot'
    check(early or stage=='plotfull','plot scope')
    stage='first' if early else 'full'
    path=ROOT/'control'
    motion='motionfirst' if early else 'motionfull'
    if not early:
        check(read(path/'compare.json')['verified'],'need full comparison')
    def get(where,what):
        rec=read(path/where/'receipt.json')
        f=path/where/(what+'.json')
        check(sha(f)==rec.get('files',rec)[what], 'chart receipt '+what)
        return read(f)
    refs=get('references','references')
    means=get(stage,'means')
    bins=get(motion,'summary')
    charts=path/'figures'
    charts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=charts) as cache:
        os.environ.update(MPLCONFIGDIR=cache,MPLBACKEND='Agg')
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import numpy as np
        mpl.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,
                             'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                             'axes.titlelocation':'left','xtick.major.size':0,'ytick.major.size':0,
                             'text.color':'#142E40','ytick.color':'#253B4A','xtick.color':'#435667',
                             'axes.labelcolor':'#435667','axes.titleweight':'bold'})
        seeds=[17] if early else SEEDS
        arms=MODELS[:6] if early else MODELS
        names=['semantic','statistics',*arms]
        labels=['Global X-CLIP','7-ch. statistics',*arms]
        c0,c1='#116B68','#BC4E2C'
        colors=[c0,c1]
        views=['clean'] if early else ['clean_crf32','crf32']
        a=np.arange(len(names))
        fig=plt.figure(figsize=(14,8),facecolor='white')
        grid=fig.add_gridspec(1,3,left=.13,bottom=.26,top=.743,right=.96,width_ratios=[1.04,.79,1.24],wspace=.27)
        ax,bx,cx=(fig.add_subplot(grid[i]) for i in range(3))
        title='First seed  /  original only' if early else 'Three seeds  /  same videos before and after one transcode'
        fig.text(.045,.922,'Original-view performance' if early else 'Detection before and after H.264 compression',fontsize=24,weight='bold')
        fig.text(.045,.865,title+'     •     K400 vs Pika training     •     9 unseen sources     •     development only',fontsize=12)
        def get_rate(v,model,k):
            q=refs[v][model] if model in refs[v] else means[v][model]['raw']
            return q[k]*100
        for axis,k,header,xmax in [(ax,'recall','Unseen macro recall',100),(bx,'fpr','Actual false positives',10)]:
            pts=[[get_rate(v,m,k) for m in names] for v in views]
            maximum=max(max(q) for q in pts)
            xmax=max(xmax,np.ceil(maximum/5)*5)
            axis.set_xlim(-xmax*.03,xmax*1.02)
            axis.set_ylim(len(names)-.35,-.75)
            axis.set_yticks(a,labels if axis==ax else ['']*len(a))
            axis.set_title(header,fontsize=13,pad=14)
            axis.set_axisbelow(True)
            axis.grid(axis='x',color='#DEE6EA',lw=.8)
            axis.axhline(1.5,color='#B9C6CA',lw=.8)
            if len(names)>8:
                axis.axhline(7.5,color='#B9C6CA',lw=.8)
            axis.axhspan(names.index('TD')-.43,names.index('TD')+.43,color='#F3F0E6',zorder=-1)
            if k=='fpr':
                axis.axvline(5,color='#756442',lw=1.15,ls='--')
            if not early:
                axis.hlines(a,*pts,color='#AABDC1',lw=2)
            for j,row in enumerate(pts):
                axis.scatter(row,a,s=59 if not j else 28,color=colors[j],edgecolor='white',lw=.65,zorder=4)
            axis.set_xlabel('Percent',labelpad=8)
        cx.set_title('Real errors by motion level',fontsize=13,pad=14)
        styles=[('TD','#154A70','o','TD'),('statistics','#B74935','s','Statistics'),
                ('semantic','#3D8550','^','Global X-CLIP')]
        for m,color,mark,label in styles:
            keys=[m] if m not in arms else [str(s)+'/'+m for s in seeds]
            items=[bins[k+'/clean'] for k in keys]
            r=np.mean([np.array(t['fp'])/np.array(t['real_n']) for t in items],axis=0)*100
            cx.plot(range(1,11),r,color=color,marker=mark,linewidth=1.9,markersize=5,label=label)
        cx.set_xticks([1,2,3,4,5,6,7,8,9,10])
        cx.set_ylim(bottom=-1,top=max(cx.get_ylim()[1]*1.15,36))
        cx.grid(axis='y',color='#DEE6EA',lw=.8)
        cx.set_ylabel('Original FPR (%)')
        cx.set_xlabel('K400 training decile  •  low to high',labelpad=8)
        cx.axhline(5,color='#756442',lw=1,ls='--')
        cx.legend(loc='upper right',frameon=False)
        fig.text(.13,.821,'●  Original',color=c0,weight='bold')
        if not early:
            fig.text(.217,.821,'●  H.264 CRF 32',color=c1,weight='bold')
        fig.text(.426,.821,'- -  5% target',color='#756442')
        fig.text(.045,.137,'O  soft threshold     S  intensity     T  intensity + history        |        D  discrete input     C  continuous input, spiking blocks     F  fully continuous     AN  dense',fontsize=10)
        fig.text(.045,.088,'Thresholds: 1,000 original real calibration clips.  Evaluation: 2,000 real and 6,876 unseen fake clips.  No semantic fusion in the temporal rows.',fontsize=10)
        fig.text(.045,.045,'Original motion bins are descriptive.  K400 training roster overlaps the upstream encoder dataset.  A laboratory transcode does not test a platform.',fontsize=10,color='#506478')
        f=charts/(stage+'.png')
        tmp=Path(cache)/'figure.png'
        fig.savefig(tmp,dpi=150)
        plt.close(fig)
        if f.exists():
            check(sha(tmp)==sha(f),'plot changed')
        else:
            tmp.replace(f)
        pin(charts/(stage+'.json'),dict(verified=True,commit=version['commit'],stage=stage,sha256=sha(f),
            sources={k:sha(path/k/'receipt.json') for k in ('references',stage,motion)}))
        print(f.name,f.stat().st_size,sha(f))


if __name__=='__main__':
    plot(sys.argv[1])
