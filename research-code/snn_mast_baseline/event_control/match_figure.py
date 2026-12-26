"""Plot the fixed development contrasts, separate operating levels from attribution."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from match_report import DOC, HELD, TOP, load

INK = '#132d47'
GRAY = '#4b6379'
GRID = '#d7e2e9'
TEAL = '#017568'
RUST = '#ae481c'
BLUE = '#265b97'


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.75,color=GRID)
    ax.tick_params(axis='both',length=0,pad=6,colors=GRAY)
    for s in ax.spines.values():
        s.set_visible(False)


def operating(ax):
    a = load('factor1/summary')
    f = load('balance1/fused')
    old = load('pair1/averages')
    entries = [('原八块主干 SD',old['SD']),('只读发放统计',a['D17_rate']),
               ('增加格点关系',a['D17_count']),('再加历史预测',a['D17_trace']),
               ('连续匹配版',a['F_trace']),('语义单路',f['semantic']),('语义＋脉冲',f[TOP])]
    style(ax)
    ys = [6.9,5.6,4.6,3.6,2.6,1.15,.15]
    for i,((label,t),y) in enumerate(zip(entries,ys)):
        d = t['crf32']
        v = d['recall']*100
        color = TEAL if i in (3,6) else BLUE if i in (4,5) else GRAY
        ax.barh(y,v,color=color,height=.50)
        ax.text(v+1.2,y,f'{v:.2f}',va='center',fontsize=12,color=color,weight='bold')
        ax.text(100,y,f"{100*d['fpr']:.2f}%",va='center',ha='right',color=INK,fontsize=12)
    ax.text(100,7.52,'实测误报',va='bottom',ha='right',color=GRAY,fontsize=11)
    ax.set_yticks(ys,[k for k,t in entries],color=INK)
    ax.set_xlim(0,102)
    ax.set_ylim(-.5,8.1)
    ax.set_xticks(range(0,81,20))
    ax.set_xlabel('九源宏召回（%）',color=GRAY,labelpad=6)
    ax.set_title('A   同片转码后的实际工作点',loc='left',fontsize=16,pad=12)


def sources(ax):
    style(ax)
    with (DOC/'sources.csv').open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['view']=='crf32' and r['source'] in HELD]
    rows.sort(key=lambda r:float(r['fusion_minus_semantic_pp']))
    ax.axvline(0,color=GRAY,lw=1)
    for i,r in enumerate(rows):
        gain = float(r['fusion_minus_semantic_pp'])
        color = RUST if gain<0 else TEAL
        ax.barh(i,gain,color=color,height=.46)
        direction = 1 if gain>=0 else -1
        ax.text(gain+direction*.45,i,f'{gain:+.2f}' if gain else '0.00',
                va='center',ha='left' if gain>=0 else 'right',color=color,fontsize=11.5)
    ax.set_yticks(range(len(rows)),[r['source']+'  '+r['n'] for r in rows],color=INK)
    ax.set_xticks([-5,0,5,10,15,20])
    ax.set_xlim(-10.8,26.4)
    ax.set_ylim(-.65,len(rows)-.35)
    ax.set_xlabel('融合减语义单路的召回差（百分点）',color=GRAY,labelpad=6)
    ax.set_title('B   九个未见来源的得失',loc='left',fontsize=16,pad=12)


def effects(ax):
    style(ax)
    levels = [('读关系 vs 只读发放统计','factor1/estimates','D17_count-rate','crf32'),
              ('17 档 vs 5 档','factor1/estimates','D17-D5_trace','crf32'),
              ('位置对齐 vs 错位重训','align1/estimates','D17_RPX-shift','crf32'),
              ('融合 vs 语义单路','robust1/fusion',TOP+'-semantic','crf32'),
              ('融合增量扣除原片差异','robust1/fusion',TOP+'-semantic','crf32_minus_clean'),
              ('时序脉冲 vs 连续','robust1/temporal',TOP+'-F_trace_rare','crf32')]
    ax.axvline(0,color=GRAY,lw=1.1)
    for i,(_,path,tag,v) in enumerate(levels):
        row = load(path)[tag][v]['recall']
        y = len(levels)-i-1
        point = 100*row['point']
        lo,hi = [100*x for x in row['recalibrated']]
        color = TEAL if lo>0 else GRAY
        ax.hlines(y,lo,hi,color=color,lw=2.4)
        ax.plot([lo,hi],[y,y],'|',color=color,markersize=9)
        ax.scatter(point,y,color=color,s=74,zorder=3,ec='white',lw=.7)
        ax.text(28,y,f'{point:+.2f}   [{lo:+.2f}, {hi:+.2f}]',fontsize=12,va='center',color=color)
    ax.set_xlim(-6,40)
    ax.set_xticks([-5,0,5,10,15,20,25])
    ax.set_ylim(-.6,len(levels)-.4)
    ax.set_yticks(range(len(levels)),[r[0] for r in levels][::-1],color=INK)
    ax.set_title('C   召回差与重抽校准的 95% 区间（百分点）',loc='left',fontsize=16,pad=14)


def render(font=None):
    if font:
        font_manager.fontManager.addfont(font)
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        family = ['Noto Sans CJK SC','Heiti TC','Microsoft YaHei','DejaVu Sans']
    plt.rcParams.update({'font.family':family,'font.size':12,'axes.titlecolor':INK,
                         'axes.unicode_minus':False,'axes.titleweight':'bold'})
    fig = plt.figure(figsize=(16,11.5),facecolor='white')
    fig.text(.044,.947,'伪事件与脉冲匹配：时序读出、融合收益与来源差异',
             color=INK,weight='bold',fontsize=24)
    fig.text(.045,.906,'H.264 CRF 32   /   原片真视频校准，目标误报 5%   /   6,876 条未见来源生成视频、2,000 条真实视频',
             color=GRAY,fontsize=14)
    operating(fig.add_axes([.15,.518,.337,.294]))
    sources(fig.add_axes([.654,.518,.31,.294]))
    effects(fig.add_axes([.20,.132,.76,.245]))
    fig.text(.045,.059,'每个来源等权。B 中数字为来源样本量。C 使用 4,000 次同片配对重抽，区间不包含方案选择的不确定性。',
             color=GRAY,fontsize=12)
    fig.text(.045,.030,'开发材料已用于选型。位置错位只作用于像素与局部轨迹的交叉关系；最后一行比较相同输入和读出的时序专家。',
             color=GRAY,fontsize=12)
    fig.savefig(DOC/'evidence.png',dpi=144,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',type=Path,help='local CJK font file, if not installed')
    render(parser.parse_args().font)
