"""Read-only comparison of held-out prediction quality and low-FPR retrieval."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from bottleneck_audit import Panel, REAL, SOURCES, VIEWS, require


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(path, seal):
    require(sha(path)==seal,'input: '+path.name)
    return path


def quality(panel,folder,record,view,keys,seeds):
    errors = {}
    for v in ['H','M']:
        rows = []
        for seed in seeds:
            file = f'{view}_{v}_{seed}.npz'
            with np.load(verify(folder/file,record['files'][file])) as b:
                require(np.array_equal(b['ids'],keys),'prediction IDs')
                rows.append(panel.align(keys,b['mse'].mean((1,2)),panel.dev))
        errors[v] = np.mean(rows,0)
    result = {}
    for k in SOURCES+[REAL]:
        group = panel.group==k
        h,m = [float(errors[v][group].mean()) for v in ('H','M')]
        result[k] = dict(n=int(group.sum()),H=h,M=m,reduction=1-m/h)
    return result


def curve(panel,dev,ranks):
    real = np.sort(dev[~panel.fake])
    level = real[-ranks]
    count = len(real)-real.searchsorted(level,side='right')
    tied = len(real)-real.searchsorted(level,side='left')-count
    portion = (ranks-count)/tied
    points = []
    for src in SOURCES:
        fake = np.sort(dev[panel.group==src])
        pos = fake.searchsorted(level,side='right')
        tie = pos-fake.searchsorted(level,side='left')
        points.append((len(fake)-pos+portion*tie)/len(fake))
    return np.mean(points,0)


def draw(report):
    fig,(a,b) = plt.subplots(1,2,figsize=(11.5,5.4),gridspec_kw={'width_ratios':[1,1.35]})
    fig.subplots_adjust(left=.118,right=.97,wspace=.32,bottom=.18,top=.80)
    fig.text(.035,.925,'Does better motion prediction identify generated video?',fontsize=16,weight='bold',color='#122f41')
    fig.text(.036,.865,'Development clips  /  K400: 2,000 real  /  9 unseen generators: 6,876 fake  /  3 matched seeds',fontsize=10,color='#415768')
    names = [REAL]+SOURCES
    loc = np.arange(len(names))
    for v,dy,color,label in [('clean',-.13,'#108477','Original'),('crf32',.13,'#bb531d','CRF32')]:
        vals = np.array([report['mse'][v][k]['reduction']*100 for k in names])
        a.scatter(vals,loc+dy,s=28,color=color,label=label)
    a.axhspan(-.5,.5,color='#eaf0f7',zorder=-2)
    a.axvline(0,color='#667987',lw=1)
    a.set_yticks(loc,['K400 (real)']+SOURCES)
    a.set_ylim(9.6,-.65)
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.285),ncol=2,frameon=False,fontsize=9)
    a.set_xlabel('MSE reduction vs. pixel history (%)',fontsize=10)
    a.set_title('A    Forecast gain by source',loc='left',fontsize=11,weight='bold',pad=10)
    a.grid(axis='x',color='#cad7de',lw=.6)
    b.set_title('B    Detection after CRF32',loc='left',fontsize=11,weight='bold',pad=10)
    b.axvline(5,color='#667987',lw=1,ls='--')
    b.grid(color='#d5dde3',lw=.6)
    for k,label,col,style in [('D','Original detector','#405268','-'),('copy','+ Simple difference','#927353',':'),
                              ('H','+ Pixel forecast','#108477','--'),('M','+ Motion forecast','#bb531d','-')]:
        data = report['crf32'][k]
        b.plot(np.array(report['fpr'])*100,np.array(data['curve'])*100,style,lw=2,color=col,label=label)
        b.scatter(100*data['fpr'],100*data['recall'],color=col,s=45,edgecolors='white',linewidths=.8,zorder=5)
    b.set(xlabel='Actual false-positive rate (%)',ylabel='Macro recall (%)',xticks=np.arange(1,9))
    b.legend(frameon=False,fontsize=9,loc='lower right')
    fig.text(.577,.039,'Dots: mean operating points after clean calibration.',fontsize=9,color='#415768')
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#a1b2bc')
        ax.tick_params(labelsize=9,length=0,pad=5)
    fig.savefig('readout.png',dpi=165)
    plt.close(fig)


def main(root):
    cfg,diag,main,ctrl = [json.loads(Path(n+'.json').read_bytes()) for n in ('config','diagnostic','result','controls')]
    path = root/cfg['control']/cfg['run']
    require(sha(Path('result.json'))==diag['result'] and sha(Path('controls.json'))==sha(path/diag['work']/'controls.json'), 'docs')
    record = json.loads(verify(path/'gpu_events/receipt.json',diag['parent']).read_bytes())
    prior = np.load(verify(root/cfg['control']/cfg['anchor'],cfg['anchor_sha']))
    metrics = np.load(verify(path/'gpu_events/scores.npz',record['scores']))
    extra = np.load(verify(path/diag['work']/'scores.npz',ctrl['scores']))
    panel = Panel(root)
    seeds = cfg['seeds']
    ranks = np.arange(20,161,5)
    out = dict(inputs={p.name:sha(p) for p in Path('.').glob('*.json')},fpr=(ranks/2000).tolist(),mse={},
               commit=Path('commit.txt').read_text().strip(),script=sha(Path(__file__)))
    cases = {'D':(prior,['D_P6'],main['endpoints']['D_P6']),
             'copy':(extra,['copy'],ctrl['endpoints']['copy'])}
    for name in ['H','S','M']:
        record_name = 'D+D_'+name
        stat = main['endpoints'][record_name]
        cases[name] = (metrics,stat['tags'],stat)
    for j,(view,key) in enumerate(zip(VIEWS,['ids','cids'],strict=True)):
        out['mse'][view] = quality(panel,path/'gpu_events',record,view,metrics[key],seeds)
        out[view] = {}
        for name,(matrix,tags,stat) in cases.items():
            vals = np.mean([curve(panel,panel.align(matrix[key],matrix[tag+'_'+view],panel.dev),ranks)
                            for tag in tags],0)
            require(abs(vals[ranks==100].item()-stat['equal'][j])<1e-12, 'replay at 5 percent')
            out[view][name] = dict(curve=vals.tolist(),fpr=stat['fpr'][j],recall=stat['recall'][j],
                                   distance=stat['equal'][j]-stat['recall'][j])
    draw(out)
    out['figure'] = sha(Path('readout.png'))
    with Path('readout.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')
    print('complete',sha(Path('readout.json')),out['figure'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
