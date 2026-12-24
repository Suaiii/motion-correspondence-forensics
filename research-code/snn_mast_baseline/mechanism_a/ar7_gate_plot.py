"""Plot the registered gate-mean lower tail for all SNN endpoints, 989, N minus T0."""
from xml.sax.saxutils import escape
from ar7_closeout import SEEDS, SOURCES, index, main as verify


def chart(steps,scores):
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1250 810" width="1250" height="810" role="img" aria-labelledby="title desc">',
         '<title id="title">近邻交换对低门值比例的影响</title>',
         '<desc id="desc">分列六端点真片和未见假片，逐步门均值低于 0.01 的片占比变化和整片得分变化。</desc>',
         '<rect width="1250" height="810" fill="white"/>',
         '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
    def text(x,y,value,size=16,bold=False,color='#152F39',anchor='middle'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(value)}</text>')
    def value(x,digits):
        if abs(x)<.5*10**(-digits):
            return f'{0:.{digits}f}'
        return f'{x:+.{digits}f}'.replace('-','−')
    text(32,39,'START   /   A-R7     ·     989 组开发祖先     ·     SNN 六个冻结端点',15,True,'#536A73','start')
    text(30,88,'低门值比例的变化集中在首个交换步',31,True,anchor='start')
    text(32,124,'每格为门均值低于 0.01 的视频占比变化，N 减 T0，单位为百分点。右列为整片平均 logit 变化。',17,False,'#536A73','start')
    text(44,187,'训练 → 未见',15,True,anchor='start')
    text(240,187,'种子',15,True)
    for t in range(3,8):
        text(360+(t-3)*158,187,'t = '+str(t),17,True)
    text(1150,187,'Δ logit',16,True)
    for j,(group,group_title) in enumerate((('989-real','开发真片'),('989-held','未见假片'))):
        y0=228+j*262
        text(34,y0,group_title,18,True,anchor='start')
        for i,d in enumerate(SOURCES):
            for k,s in enumerate(SEEDS):
                y=y0+31+34*(i*3+k)
                text(90,y+5,'H → W' if d=='H' else 'W → H',16,False)
                text(240,y+5,s,16,s=='103')
                key=s,d,'i1d1',group
                for t in range(3,8):
                    a,b=[steps[key+(mode,str(t))] for mode in ('N','T0')]
                    delta=100*(int(a['low'])-int(b['low']))/989
                    color='#96401F' if delta>0 else '#235D93'
                    x=360+158*(t-3)
                    opacity=.05+.95*min(1,abs(delta)/45)
                    out.append(f'<rect x="{x-75}" y="{y-16}" width="150" height="32" rx="4" fill="{color}" fill-opacity="{opacity:.4f}"/>')
                    text(x,y+5,value(delta,2),16,abs(delta)>5,'white' if opacity>.64 else '#102A36')
                text(1150,y+5,value(float(scores[key+('N',)]['delta']),3),16,True)
    text(32,741,'蓝色表示低门值比例下降，棕色表示上升。色深按绝对变化计，0 至 45 个百分点。每格 989 片。',16,False,'#536A73','start')
    text(32,774,'步号从 0 开始。范围判据另按全部目标步合计，兼查高门值和三项动态范围。这里的方向与主召回差相反。',16,False,'#536A73','start')
    return '\n'.join(out+['</g></svg>'])


if __name__=='__main__':
    verify()
    print(chart(index('steps','seed source arm group method t'),index('scores','seed source arm group method')))
