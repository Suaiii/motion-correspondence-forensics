"""Draw a compact report using only checked event-split aggregates."""
from functools import lru_cache
from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont
from tables import inputs, read, HERE

D = 2
NAVY, TEXT, MUTED, GRID = '#122F44','#223F53','#516878','#D7E2E7'
CORAL, BLUE, TEAL, PAPER = '#B94A2E','#355DA2','#047566','#F2F7F9'


@lru_cache(None)
def font(size,bold):
    p = Path('/System/Library/Fonts')/('STHeiti Medium.ttc' if bold else 'STHeiti Light.ttc')
    if p.exists():
        return ImageFont.truetype(str(p),size*D,index=1)
    return ImageFont.truetype(os.environ['CJK_FONT'],size*D)


def main():
    _,est,_,_,ci = inputs()
    ledger = read('bridge.json')['SD']
    im = Image.new('RGB',(1580*D,1140*D),'white')
    d = ImageDraw.Draw(im)
    def txt(x,y,s,size=22,c=TEXT,b=False,anchor='lm'):
        d.text((x*D,y*D),s,fill=c,font=font(size,b),anchor=anchor)
    def line(x,y,x1,y1,c=GRID,w=1):
        d.line((x*D,y*D,x1*D,y1*D),fill=c,width=w*D)
    def bar(x,y,x1,y1,c):
        d.rectangle((x*D,y*D,x1*D,y1*D),fill=c)
    bar(0,0,1580,137,NAVY)
    txt(52,49,'结构变化最容易让检测器漏判，帧差的价值主要体现在组合中',38,'white',True)
    txt(54,101,'九个未见生成来源等权  /  单次 H.264 CRF32  /  独立 1,000 条原片真片定阈值，目标误报 5%  /  开发诊断',22,'#D6E7F1')
    txt(52,181,'A   冻结检测器：只替换某组输入后，还能检出多少？',29,NAVY,True)
    txt(1525,181,'568 假、512 真，三个种子均值',21,MUTED,False,'rm')
    txt(54,236,'九源召回 / 实际误报',21,MUTED,True)
    cols = [439,745,1051,1357]
    for x,label,col in zip(cols,['原片','只换结构变化','只换帧差','完整转码'],[TEXT,CORAL,BLUE,TEXT]):
        txt(x,236,label,24,col,True,'mm')
    line(53,263,1527,263)
    for i,(arm,label) in enumerate([('OD','原写入 SNN'),('SD','保强度 SNN'),('SF','保强度全连续')]):
        y = 298+i*62
        if i==1:
            bar(53,y-30,1527,y+30,PAPER)
        txt(62,y,arm+'   '+label,24,TEXT,True)
        for x,code,col in zip(cols,['000','100','010','111'],[TEXT,CORAL,BLUE,TEXT]):
            v,f = [est[arm][k][code]['point'] for k in ('recall','fpr')]
            txt(x+4,y,f'{100*v:.2f}%',29,col,True,'rm')
            txt(x+12,y,f'/ {100*f:.2f}%',20,MUTED)
    line(53,456,1527,456,NAVY,2)
    txt(52,501,'B   统计探针：在另两组上加回一组并重新拟合，宏召回提高多少？',29,NAVY,True)
    txt(1525,501,'6,876 假、2,000 真',21,MUTED,False,'rm')
    txt(54,550,'百分点，短线为重抽原片校准的 95% 区间。每种组合各自定阈值。',21,MUTED)
    for i,(view,label,col) in enumerate([('clean','原片',BLUE),('crf32','完整转码',TEAL)]):
        x0 = 300+i*645
        px = lambda t:x0+20*t
        txt(x0+215,593,label,24,col,True,'mm')
        for t in (-4,0,4,8,12,16):
            x = px(t)
            line(x,624,x,786,MUTED if t==0 else GRID,2 if t==0 else 1)
            txt(x,811,str(t),19,MUTED,False,'mm')
        for j,(k,g) in enumerate([('011','结构变化'),('101','帧差'),('110','局部轨迹')]):
            if i==0:
                txt(61,650+54*j,g,23,TEXT,True)
            item = ci['111-'+k][view]['recall']
            lo,hi = [v*100 for v in item['recalibrated']]
            val = item['point']*100
            y = 650+54*j
            line(px(lo),y,px(hi),y,col,4)
            for x in [px(lo),px(hi)]:
                line(x,y-8,x,y+8,col,2)
            x = px(val)
            d.ellipse(((x-8)*D,(y-8)*D,(x+8)*D,(y+8)*D),fill=col)
            txt(x0+346,y,f'{val:+.2f}',25,col,True)
    line(53,846,1527,846,NAVY,2)
    txt(52,890,'同片交集   保强度 SNN 漏判时，七路统计探针在转码片上还能检出多少？',27,NAVY,True)
    for i,(g,k,label,col) in enumerate([('held','lost','新增漏检中检出',TEAL),('held','persistent','两次都漏中检出',BLUE),
                                        ('kinetics400','crf_negative','原判真片中新增误报',CORAL)]):
        x = 56+494*i
        rec = ledger[g][k]
        v,n = rec['crf']['111'],rec['n']
        txt(x,950,label,22,MUTED)
        txt(x,1002,f'{v} / {n}   ({v/n:.2%})',31,col,True)
    bar(0,1051,1580,1140,PAPER)
    txt(53,1094,'交集按视频 × 种子计次，三项分母不同。互补命中并非等误报融合收益；单次转码不能代表真实平台。',22,MUTED)
    im.resize((1580,1140),Image.Resampling.LANCZOS).save(HERE/'event_split.png',optimize=True)


if __name__=='__main__':
    main()
