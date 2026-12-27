"""Per-source paired misses and recoveries, using only the archived counts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

DOC = Path(__file__).resolve().parents[3]/'research/records/2026-12-26-snn-event-next'
INK, GRAY = '#15304a', '#445f74'
COLORS = ['#2b4c72', '#b44916', '#ade0d4', '#137567']
LABELS = ['原片、转码都漏', '转码新增漏检', '转码补回', '两次都检出']
KEYS = ['neither', 'first_only', 'second_only', 'both']


def render():
    d = json.loads((DOC/'misses.json').read_bytes())['clean_vs_crf32']['DI']
    cells = d['cells']
    sources = sorted(json.loads((DOC/'reference.json').read_bytes())['sources'],
                     key=lambda s: -cells[s]['neither']/cells[s]['n'])
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ['Heiti TC','Noto Sans CJK SC','Microsoft YaHei','PingFang SC'] if f in installed]
    if not fonts:
        raise RuntimeError('Install a supported Chinese font, e.g. Noto Sans CJK SC')
    plt.rcParams.update({'font.family':[fonts[0],'DejaVu Sans'], 'font.size':12, 'text.color':INK})
    fig = plt.figure(figsize=(13, 8.1), facecolor='white')
    fig.text(.04,.926,'脉冲时序专家漏掉的假片，主要在原片就没认出来',size=20,weight='bold')
    fig.text(.04,.867,'6,876 条未见来源假片逐片配对   /   原片与同片 H.264 CRF 32   /   目标误报 5%，冻结阈值',
             color=GRAY,size=13)
    fig.legend(handles=[Patch(color=c,label=k) for c,k in zip(COLORS,LABELS)],
               ncol=4,loc='center left',bbox_to_anchor=(.03,.803),frameon=False)
    ax = fig.add_axes([.038,.154,.935,.595])
    ax.set(xlim=(-26,143),ylim=(-.5,11))
    ax.set_axis_off()
    for x,label,align in [(-25,'来源','left'),(-2,'片数','right'),(0,'占本来源假片的比例','left'),
                          (113,'原片召回','center'),(134,'转码召回','center')]:
        ax.text(x,10.55,label,color=GRAY,ha=align,va='center')
    ax.hlines([10,8.75],-25,142,colors='#d7e2e9',linewidth=1)
    for i,label in enumerate(['九源等权',*sources]):
        y = 9.38 if not i else 9-i
        if not i:
            v, n = d['macro_cell_probabilities'], '—'
        else:
            n = cells[label]['n']
            v = {k:cells[label][k]/n for k in KEYS}
        ax.text(-25,y,label,va='center')
        ax.text(-2,y,f'{n:,}' if i else n,va='center',ha='right',color=GRAY)
        left = 0
        for j,(key,color) in enumerate(zip(KEYS,COLORS)):
            w = 100*v[key]
            ax.barh(y,w,left=left,height=.68,color=color)
            if w >= 8:
                ax.text(left+w/2,y,f'{w:.1f}',color=INK if j==2 else 'white',
                        va='center',ha='center',fontsize=10.5)
            left += w
        for x,key in [(113,'first_only'),(134,'second_only')]:
            ax.text(x,y,f"{v['both']+v[key]:.2%}",va='center',ha='center')
    fig.text(.04,.079,'每行四段合计 100%，小于 8% 的段省略数字。转码漏检为深蓝与橙色之和，转码召回为两段绿色之和。',
             color=GRAY,fontsize=11)
    fig.text(.04,.036,'首行为各来源等权平均，其余按两次都漏的比例排序。开发样本已用于选型；Sora 只有 56 条。',
             color=GRAY,fontsize=11)
    fig.savefig(DOC/'misses.png',dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    render()
