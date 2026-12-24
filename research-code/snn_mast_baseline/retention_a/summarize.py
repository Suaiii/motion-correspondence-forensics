"""Reconcile local aggregate evidence and render the prespecified primary contrasts."""
import argparse
import json
from math import ceil, floor, hypot, isfinite, sqrt
from statistics import median
from xml.sax.saxutils import escape
from recount import DOC,close,main as recount,records,require,totals

FOLDER = DOC/'results'
ARMS = ('i1d1','i1d0')
DIRECTIONS = ('H','W')
PAIRS = ('CtoP','UtoP','UtoC')


def match_dose():
    pairs = records(FOLDER,'matches')
    dose = records(FOLDER,'dose')
    balance = records(FOLDER,'balance')
    require([len(x) for x in (pairs,dose,balance)]==[84,1008,12],'coverage')
    lookup = {}
    for r in pairs:
        key = tuple(r[k] for k in ('arm','train','seed','group'))
        require(key not in lookup and r['p']!=r['c'],'distinct pair')
        lookup[key] = r
        for c in ('p','c'):
            require(0<=int(r[c])<20 and int(r[c+'_flat'])==int(r['group'])*20+int(r[c]),key)
        a,b = float(r['p_sd']),float(r['c_sd'])
        gap = abs(float(r['p_mean'])-float(r['c_mean']))
        close(hypot(gap,a-b),r['distance'])
        close(gap*sqrt(2)/hypot(a,b),r['abs_smd'])
        close(a/b,r['sd_ratio'])
        require(int(r['activity_flag'])==int(float(r['abs_smd'])>.25 or not .8<=a/b<=1.25),key)
    for r in dose:
        p = lookup[tuple(r[k] for k in ('arm','train','seed','group'))]
        require(p[r['condition'].lower()]==r['channel'] and r['clips']==r['panel'],'dose mask join')
        n = int(r['positions'])
        require(n==1372*int(r['clips']) and int(r['changed_clips'])<=int(r['clips']),'dose denominator')
        close(float(r['changed'])/n,r['changed_fraction'])
        close(float(r['l1'])/n,r['mean_abs'])
        close(float(r['up'])+float(r['down']),r['changed'])
        close((float(r['sum_donor'])-float(r['sum_u']))/n,float(r['signed'])/n)
        require(0<=float(r['l1'])<=float(r['changed'])<=n,'range')
        for c in ('u','donor'):
            require(0<=float(r[c+'_sat'])+float(r[c+'_zero'])<=n,'response extrema')
    for b in balance:
        match = [p for p in pairs if all(p[k]==b[k] for k in ('arm','train'))]
        require(len(match)==21 and sum(int(x['activity_flag']) for x in match)==int(b['activity_flags']),'match counts')
        close(median(float(p['abs_smd']) for p in match),b['median_abs_smd'])
        for cond in 'PC':
            close(median(abs(float(p[cond.lower()+'_d'])) for p in match),b['median_abs_'+cond.lower()+'_d'])
            r = [v for v in dose if v['panel']=='989' and v['condition']==cond and all(v[k]==b[k] for k in ('arm','train','role'))]
            n = sum(int(v['positions']) for v in r)
            require(n==int(b[cond+'_positions'])==989*9604*3,'positions per direction')
            close(sum(int(v['changed_clips']) for v in r)/(989*21),b[cond+'_clip_channel_coverage'])
            for field in ('l1','changed','u_zero','donor_zero','u_sat','donor_sat'):
                close(sum(float(v[field]) for v in r)/n,b[cond+'_'+field])
        if float(b['C_l1']):
            close(float(b['P_l1'])/float(b['C_l1']),b['P_to_C_l1'])
    print('matched and dose tables verified',len(pairs),len(dose),len(balance))


def receipts():
    r = json.loads((FOLDER/'receipt.json').read_text())
    check = r['resources']
    calls = [v for group in r['logs'].values() for v in group]
    gpu = [v for v in calls if v['gpu']]
    require(r['original_stop']['exit']['exit_code']==r['original_stop']['first_verify'][0]['exit']==1,'original audit stop')
    require(r['verification']['stats_sha256']==r['original_stop']['anchors']['stats.json'],'stats persistence')
    require(r['verification_snapshot']['commit']==json.loads((FOLDER/'exit.json').read_text())['verification_commit'],'audit version')
    for k in ('config_sha256','prereg_sha256'):
        require(r['verification_snapshot'][k]==r['inputs']['snapshot'][k],'protocol drift')
    require(r['training'] is False and r['conditions']==list('UPC') and len(r['models'])==12,'matrix')
    require(len(gpu)==check['locked_calls'] and all(not v['exit'] for v in calls),'job exits')
    close(sum(v['wait_s'] for v in gpu),check['wait_s'])
    close(sum(v['seconds']-v['wait_s'] for v in gpu),check['locked_wall_less_wait_s'])
    require(max(m['peak_bytes'] for m in r['models'].values())==check['peak_bytes'],'peak')
    for tag,m in r['models'].items():
        require(m['tag']==tag and m['commit']==r['commit'] and m['unchanged'] and m['buffers']>0 and m['verified']==2979,tag)
        require(r['inputs']['models'][tag]['checkpoint_sha256']==m['checkpoint_sha256'],tag)
        for name,x in m['checks'].items():
            require(x['count']==(400 if name=='cal' else 2979) and x['fixed_flips']==x['reranked_flips']==[0,0] and
                    x['max_abs']<=(0 if name=='empty' else 1e-5),tag)
    print('model and resource receipts verified',len(calls))


def plot(idx):
    """SVG with common pp scale, no plot of independent samples or deployment claims."""
    panels = [('i1d1','离散'),('i1d0','连续'),('i1d1-i1d0','离散减连续')]
    lines = []
    for pair in PAIRS[:2]:
        for arm,name in panels:
            for d,title in [('H','H → W'),('W','W → H'),('macro','宏平均')]:
                r = idx['989','fixed5',d,arm,pair,'gain_pp']
                x,lo,hi = [float(r[k]) for k in ('point','lo','hi')]
                require(all(isfinite(v) for v in (x,lo,hi)),'finite plot')
                lines.append((pair,name,title,x,lo,hi))
    low = min(-.5,floor(2*min(r[4] for r in lines))/2)
    high = max(1,ceil(2*max(r[5] for r in lines))/2)
    def px(val):
        return 315+530*(val-low)/(high-low)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="908" viewBox="0 0 1160 908" role="img" aria-label="冻结模型净错误改善及配对区间">',
           '<rect width="1160" height="908" fill="#ffffff"/>',
           '<g font-family="PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#163146">']
    def text(x,y,s,size=16,weight=400,anchor='start',color='#163146'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')
    text(38,44,'恢复训练判别通道后，净错误减少了多少？',27,650)
    text(39,77,'989 组开发来源  ·  400 真片原片校准  ·  固定 5% 工作点  ·  三种子  ·  正值表示 P 更好',16)
    text(1121,77,'百分点  [配对 95% 区间]',16,500,'end')
    for block,title in enumerate(('与匹配通道 C 比较     E(C) − E(P)','与转码原路 U 比较     E(U) − E(P)')):
        top = 98+block*365
        svg.append(f'<rect x="29" y="{top}" width="1100" height="33" rx="4" fill="#e9f0f5"/>')
        text(42,top+23,title,17,600)
        for j in range(3):
            svg.append(f'<rect x="30" y="{top+108+99*j}" width="1098" height="30" fill="#f1f6f8"/>')
        step = .25 if high-low<=2.5 else (.5 if high-low<=5 else 1)
        for k in range(ceil(low/step),floor(high/step)+1):
            val = k*step
            x = px(val)
            color = '#667a8e' if not val else '#d6dfe6'
            svg.append(f'<path d="M{x},{top+39}v296" stroke="{color}" stroke-width="{2 if not val else 1}"/>')
            text(x,top+354,f'{val:g}',14,450,'middle')
        for j,(_,name,d,point,lo,hi) in enumerate(lines[block*9:block*9+9]):
            y = top+57+33*j
            if j%3==1:
                text(44,y+5,name,16,550)
            w = 650 if j%3==2 else 400
            text(225,y+5,d,15,w,'middle')
            color = ['#006e68','#355da6','#76528d'][j//3]
            x0,x1,x = map(px,(lo,hi,point))
            svg.append(f'<path d="M{x0},{y}H{x1}M{x0},{y-5}v10M{x1},{y-5}v10" stroke="{color}" stroke-width="2.2"/>')
            svg.append(f'<circle cx="{x}" cy="{y}" r="{5.5 if w==650 else 4.5}" fill="{color}"/>')
            shown = '0.000' if abs(point)<1e-12 else f'{point:+.3f}'
            text(1112,y+5,f'{shown}   [{lo:+.3f}, {hi:+.3f}]',16,w,'end',color)
    text(40,859,'E 是实际误报率与未见假片漏检率的均值。区间按来源三元组与整种子共同重抽 4,000 次。',15)
    text(40,884,'离散臂两项宏改善均须达到 0.5 pp，并通过方向、误报、去一和区间检查。使用原片的恢复仅供离线诊断。',15)
    svg.append('</g></svg>')
    (DOC/'paired.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plot',action='store_true')
    args = p.parse_args()
    recount()
    match_dose()
    receipts()
    idx,_ = totals(FOLDER)
    if args.plot:
        plot(idx)
