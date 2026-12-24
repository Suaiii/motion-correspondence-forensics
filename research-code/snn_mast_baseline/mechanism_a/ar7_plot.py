"""Deterministic A-R7 paired-interval plot. No model, remote files or extra libraries."""
from math import ceil
from xml.sax.saxutils import escape
from ar7_closeout import index,main as verify

ROWS = [('三种子宏差','macro','point'),('H → W','H','point'),('W → H','W','point'),
        ('仅 101','macro','s101'),('仅 103','macro','s103'),('仅 107','macro','s107'),
        ('去 101','macro','omit101'),('去 103','macro','omit103'),('去 107','macro','omit107')]
COLS = [('i1d1','SNN','#00665C'),('i1d0','匹配连续臂','#9A4D26'),('excess','离散减连续','#524693')]
INK = '#152F39'
GRAY = '#536A73'


def chart(data):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1350 864" width="1350" height="864" role="img" aria-labelledby="title desc">',
           '<title id="title">冻结 B4 D 的顺序干预与删种子分析</title>',
           '<desc id="desc">T0 减 N 的等实测百分之五误报未见召回差，按双方向、种子及删一种子分解。三列共用刻度。</desc>',
           '<rect width="1350" height="864" fill="#fff"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif" font-variant-numeric="tabular-nums">']
    def text(x,y,label,size=16,weight=400,color=INK,align='start'):
        out.append(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{escape(label)}</text>')
    def line(x,y,u,v,col,width=1):
        out.append(f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{col}" stroke-width="{width}"/>')
    def extract(d,arm,field):
        row=data['989','T0-N',d,arm,'equal5|held']
        names = ('point','lo','hi') if field=='point' else (field,field+'_lo',field+'_hi')
        return [100*float(row[k]) for k in names]
    text(34,37,'START   /   A-R7      ·      B4 D 冻结推理      ·      989 组开发祖先',15,600,GRAY)
    text(32,86,'保留近两步的真实顺序，未见召回改变多少？',33,700)
    text(34,122,'原序 T0 减近邻交换 N，等实测 5% 误报。正值表示原序检出更多，负值表示交换后检出更多。',18,400,GRAY)
    line(34,145,1316,145,'#B8C7CC')
    text(34,181,'比较范围',17,600)
    text(34,211,'百分点',14,400,GRAY)
    bound=max(2,2*ceil(max(abs(x) for _,d,f in ROWS for arm,_,_ in COLS for x in extract(d,arm,f))/2))
    for i,(title,d,field) in enumerate(ROWS):
        y=255+57*i
        if i in (0,7):
            bg='#E5F3F0' if not i else '#F4F2FB'
            out.append(f'<rect x="20" y="{y-27}" width="1310" height="54" rx="5" fill="{bg}"/>')
        if i in (3,6):
            line(34,y-29,1316,y-29,'#B8C7CC')
        text(34,y+6,title,17,700 if i in (0,7) else 500)
    for c,(arm,title,col) in enumerate(COLS):
        left=165+c*392
        text(left,181,title,20,700,col)
        text(left+191,181,'差值  [95% 区间]',15,600,GRAY)
        def px(x):
            return left+83+83*x/bound
        for tick in (-bound,-bound/2,0,bound/2,bound):
            line(px(tick),229,px(tick),738,'#788F99' if tick==0 else '#DAE3E7',1.6 if tick==0 else 1)
            text(px(tick),211,f'{tick:g}'.replace('-','−'),13,400,GRAY,'middle')
        for i,(_,d,k) in enumerate(ROWS):
            m,lo,hi=extract(d,arm,k)
            y=255+57*i
            line(px(lo),y,px(hi),y,col,2.3)
            for v in (lo,hi):
                line(px(v),y-4,px(v),y+4,col,1.7)
            out.append(f'<circle cx="{px(m):.2f}" cy="{y}" r="5.2" fill="{col}" stroke="white" stroke-width="1.2"/>')
            label=f'{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]'.replace('-','−')
            text(left+191,y+5,label,15,700 if i in (0,7) else 500,col)
    line(34,739,1316,739,'#B8C7CC')
    text(34,774,'前三行对祖先和完整种子配对重抽 4,000 次。下六行固定保留的种子，沿用相同的祖先重抽。',16,400,GRAY)
    text(34,806,'仅第一行的 SNN 宏差是主量。H → W 表示在 HunyuanVideo 上训练、在未见 Wan2.1 上计召回，反向同理。',16,400,GRAY)
    text(34,838,'等误报用于诊断排序。固定校准阈值的误报与漏检代价、干预剂量和门图尺度另列于报告。',16,400,GRAY)
    return '\n'.join(out+['</g></svg>'])


if __name__=='__main__':
    verify()
    print(chart(index('contrasts','panel contrast source arm metric')))
