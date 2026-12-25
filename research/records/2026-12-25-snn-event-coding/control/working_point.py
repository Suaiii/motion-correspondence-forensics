"""Chinese screen figure from sealed aggregates, using Pillow and a local Chinese font."""
import os
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tables import HELD, ROOT, load, verify

INK, SUB, GRID = '#122C3F','#496378','#DCE6EC'
NATIVE, FIXED, EQUAL = '#15645F','#AF4127','#235989'
SCALE = 2


@lru_cache(None)
def face(size, bold):
    font = 'STHeiti Medium.ttc' if bold else 'STHeiti Light.ttc'
    path = Path('/System/Library/Fonts')/font
    if path.exists():
        return ImageFont.truetype(str(path), size*SCALE, index=1)
    return ImageFont.truetype(os.environ['CJK_FONT'], size*SCALE)


def plot(stage):
    assert stage in ('paired','full')
    rec = load(stage+'_receipt')
    table = verify(stage+'_means', rec['files']['means'])
    refs = verify('references_references', rec['files']['references'])
    if stage == 'full':
        assert load('compare')['verified']
    w,h = 1560,1140
    im = Image.new('RGB',(w*SCALE,h*SCALE),'white')
    draw = ImageDraw.Draw(im)
    def text(x,y,s,size=22,color=INK,b=False,at='lm'):
        draw.text((x*SCALE,y*SCALE),s,font=face(size,b),fill=color,anchor=at)
    def line(x,y,x2,y2,color=GRID,width=1):
        draw.line(tuple(round(v*SCALE) for v in (x,y,x2,y2)),fill=color,width=width*SCALE)
    def dot(x,y,r,c):
        draw.ellipse(tuple(round(v*SCALE) for v in (x-r,y-r,x+r,y+r)),fill=c)
    def rect(x,y,x2,y2,c):
        draw.rectangle(tuple(round(v*SCALE) for v in (x,y,x2,y2)),fill=c)
    def get(a,v):
        if a in ('semantic','statistics'):
            return refs[v][a]
        return table[v][a]['raw']
    def value(a,v,k):
        z = get(a,v)
        if k in HELD:
            entry = z['source'][k]
            return 100*(entry['rate'] if isinstance(entry,dict) else entry)
        return 100*z[k]
    def delta(a,b,k,v='crf32'):
        return value(a,v,k)-value(b,v,k)

    text(54,56,'转码后，原片阈值还能检出多少伪造视频？',41,INK,True)
    text(55,112,'K400 / Pika 训练   ·   6,876 条未见生成视频，九来源等权   ·   2,000 条真片   ·   同片 H.264 CRF 32',23,SUB)
    line(55,149,1505,149,INK,2)
    text(55,186,'01   召回率与实际误报率',27,INK,True)
    for x,c,s in [(595,NATIVE,'原片'),(820,FIXED,'转码，沿用原阈值'),(1150,EQUAL,'转码，等 5% 误报诊断')]:
        dot(x,186,7,c)
        text(x+19,186,s,21,c,True)
    models = [('semantic','全局语义'),('statistics','七路统计'),('OD','OD   原写入，离散'),
              ('SD','SD   保强度，离散'),('TD','TD   加历史，离散'),
              ('SF','SF    保强度，全连续'),('TF','TF    加历史，全连续')]
    if stage=='full':
        models.append(('AN','AN   原写入，稠密'))
    x0 = 292
    text(55,238,'模型 / 单路',20,SUB)
    for n in (0,20,40,60,80):
        ax = x0+7.45*n
        line(ax,261,ax,589)
        text(ax,238, f'{n}%',18,SUB,at='mm')
    for x,c,s in [(1063,NATIVE,'原片召回'),(1205,FIXED,'转码召回'),(1349,EQUAL,'等误报召回'),(1498,INK,'转码误报')]:
        text(x,238,s,19,c,True,'rm')
    for i,(a,label) in enumerate(models):
        y=281+42*i
        text(55,y,label,21,INK,a in ('OD','SD','TD'))
        if i==2:
            line(55,y-21,1505,y-21)
        pos=[value(a,'clean','recall'),value(a,'crf32','recall'),value(a,'crf32','eq')]
        xp=[x0+7.45*p for p in pos]
        line(min(xp),y,max(xp),y,'#A7B9C4',2)
        for shift,x,c in zip((-7,0,7),xp,(NATIVE,FIXED,EQUAL)):
            dot(x,y+shift,5.8,c)
        for x,c,p in zip((1063,1205,1349,1498),(NATIVE,FIXED,EQUAL,INK),(*pos,value(a,'crf32','fpr'))):
            text(x,y,f'{p:.2f}%',21,c,True,'rm')
    line(55,605,1505,605,INK,2)
    text(55,646,'02   这两步改动分别影响了哪些来源？',27,INK,True)
    text(1500,646,'固定阈值下的召回差，单位：百分点',20,SUB,at='rm')
    text(55,697,'来源',20,SUB)
    for i,g in enumerate(HELD):
        x=400+129*i
        n=refs['crf32']['semantic']['source'][g]['n']
        text(x,688,g,18,INK,True,'mm')
        text(x,715,f'n={n:,}',17,SUB,at='mm')
    for j,(v,a,b,label) in enumerate([('clean','SD','OD','原片：保强度 SD − OD'),
                                      ('crf32','SD','OD','转码：保强度 SD − OD'),
                                      ('clean','TD','SD','原片：加历史 TD − SD'),
                                      ('crf32','TD','SD','转码：加历史 TD − SD')]):
        y=759+48*j
        text(55,y,label,21,INK,True)
        for i,g in enumerate(HELD):
            x=400+129*i
            z=delta(a,b,g,v)
            t=min(abs(z)/14,1.)
            end=(125,204,188) if z>=0 else (246,164,134)
            color=tuple(round(246*(1-t)+k*t) for k in end)
            rect(x-62,y-22,x+62,y+22,color)
            text(x,y,f'{z:+.2f}' if abs(z)>=.005 else '0.00',20,INK,abs(z)>=2,'mm')
    line(55,950,1505,950,GRID,2)
    text(55,989,'固定阈值：每个模型用另 1,000 条原片真视频校准一次。蓝色诊断使用开发真片分数，仅比较排序能力。',21,INK)
    text(55,1034,'时序模型按 17、29、43 三个种子平均。全局语义和统计参照各拟合一次。下表绿色表示增加，橙色表示减少。',20,SUB)
    text(55,1083,'2026-12-25   /   snn_event_20261225_v1     ·     仅供开发分析；单次实验室重编码，未测试真实平台或独立真实库。',19,SUB)
    out = ROOT/'working_point.png' if stage=='full' else Path(sys.argv[2])
    im.resize((w,h),Image.Resampling.LANCZOS).save(out)
    print(out)


if __name__ == '__main__':
    plot(sys.argv[1])
