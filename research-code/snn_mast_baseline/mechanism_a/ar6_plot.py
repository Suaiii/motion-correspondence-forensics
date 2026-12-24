"""Render frozen-condition paired effects and their intervals from validated tables."""
from math import floor, log10
from xml.sax.saxutils import escape

from ar6_closeout import index, main as verify


NAMES = [('T0-T2','保留输入历史'),('T0-T1_restore','恢复时间位置后'),('T0-T3','相邻与延迟'),
         ('T0-T1','整体置换'),('T0-T1_head','仅置换读出'),('aligned-T0','对齐与同格'),('aligned-sham','对齐与错配')]
COLUMNS = [('0.05|fixed|held','固定 T0 阈值'),('equal5|held','等实测 5% 误报')]
ARMS = [('i1d1','#006D70'),('i1d0','#AC4E20')]


def chart(data):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 834" width="1240" height="834" role="img" aria-labelledby="title desc">',
           '<title id="title">冻结 B4 D 的未见召回变化</title>',
           '<desc id="desc">按预注册顺序分别列出 SNN 与连续臂固定阈值及等误报下的双方向宏差和配对区间。</desc>',
           '<rect width="1240" height="834" fill="white"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif" fill="#132E3C">']
    def text(x,y,value,size=16,weight=400,color='#132E3C',anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(value)}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        out.append(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    def point(x,y,j):
        color = ARMS[j][1]
        if j==0:
            out.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')
        else:
            out.append(f'<rect x="{x-4.5:.2f}" y="{y-4.5}" width="9" height="9" fill="{color}"/>')
    def vals(name,arm,metric):
        row = data['989',name,'macro',arm,metric]
        return [float(row[k])*100 for k in ('point','lo','hi')]
    text(32,38,'A-R6     /     B4 D     /     989 组开发祖先',15,600,'#526B78')
    text(30,81,'冻结权重下，未见生成器召回改变了多少？',31,700)
    for i,title in enumerate(('SNN','匹配连续')):
        point(962+103*i,69,i)
        text(977+103*i,75,title,17,600,ARMS[i][1])
    text(32,115,'左项减右项，单位为百分点。点为双方向三种子宏差，线为 4,000 次配对重抽的 95% 区间。',17,400,'#526B78')
    line(32,136,1208,136,'#B6C7CF')
    text(32,171,'干预比较',19,600)
    text(32,197,'首行为唯一主项',14,400,'#526B78')
    out.append('<rect x="20" y="211" width="1200" height="76" rx="8" fill="#EAF5F3"/>')
    for j,(name,subtitle) in enumerate(NAMES):
        y = 249+76*j
        if j:
            line(32,y-38,1208,y-38,'#DCE5E9')
        text(32,y-4,name.replace('-',' − '),18,600)
        text(32,y+19,subtitle,14,400,'#526B78')
    for i,(metric,title) in enumerate(COLUMNS):
        x = 245+i*497
        text(x,171,title,19,600)
        text(x+265,171,'宏差  [95% 区间]',15,500,'#526B78')
        limit = max(abs(v) for name,_ in NAMES for arm,_ in ARMS for v in vals(name,arm,metric))
        power = 10**floor(log10(max(limit,.001)))
        bound = min(k*power for k in (1,1.5,2,2.5,3,4,5,6,8,10,12) if k*power>=limit)
        def axis(v):
            return x+114+114*v/bound
        for tick in (-bound,-bound/2,0,bound/2,bound):
            at = axis(tick)
            line(at,211,at,743,'#839AA6' if tick==0 else '#DCE5E9',1.5 if tick==0 else 1)
            text(at,198,f'{tick:g}',14,400,'#526B78','middle')
        for j,(name,_) in enumerate(NAMES):
            for k,(arm,color) in enumerate(ARMS):
                y = 236+j*76+k*26
                m,lo,hi = vals(name,arm,metric)
                line(axis(lo),y,axis(hi),y,color,2)
                for v in (lo,hi):
                    line(axis(v),y-4,axis(v),y+4,color,1.5)
                point(axis(m),y,k)
                label = f'{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]'.replace('-', '−')
                text(x+265,y+5,label,15,600,color)
    line(32,744,1208,744,'#B6C7CF')
    text(32,779,'固定阈值取各端点 T0 校准真片第 21 大分数。等误报按开发真片同分组插值，仅用于诊断。',16,400,'#526B78')
    text(32,806,'横轴按列标注。区间描述开发不确定性，单看召回无法判定误报代价。',16,400,'#526B78')
    out.append('</g></svg>')
    return '\n'.join(out)


if __name__=='__main__':
    verify()
    print(chart(index('frozen_contrasts','panel contrast source arm metric')))
