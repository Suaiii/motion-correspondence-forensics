"""Draw a report figure from verified paired contrasts, with actual FPR next to recall."""
from functools import lru_cache
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from tables import inputs, HERE, ARMS, KEYS

INK, MUTE, GRID = '#132E44','#415A70','#C9D8E0'
COLORS = ('#125D70','#C04B2C','#60469E')
R = 2


@lru_cache(None)
def font(size,bold):
    p = Path('/System/Library/Fonts')/('STHeiti Medium.ttc' if bold else 'STHeiti Light.ttc')
    return ImageFont.truetype(str(p),size*R,index=1) if p.exists() else ImageFont.truetype(os.environ['CJK_FONT'],size*R)


def main():
    _,est = inputs()
    im = Image.new('RGB',(1520*R,1020*R),'white')
    d = ImageDraw.Draw(im)
    def text(x,y,s,size=21,c=INK,b=False,anchor='lm'):
        d.text((x*R,y*R),s,fill=c,font=font(size,b),anchor=anchor)
    def line(x,y,x1,y1,c=GRID,w=1):
        d.line((x*R,y*R,x1*R,y1*R),fill=c,width=w*R)
    def dot(x,y,c):
        d.ellipse(((x-6)*R,(y-6)*R,(x+6)*R,(y+6)*R),fill=c)
    text(55,57,'同片转码：哪一路让生成片跌出检出阈值？',39,INK,True)
    text(56,112,'未见九源 568 条，来源等权   /   K400 真片 512 条   /   3 个种子   /   阈值由另 1,000 条原片真片冻结，目标误报 5%',22,MUTE)
    line(55,150,1465,150,INK,2)
    text(55,192,'01   九源召回率  /  实际误报率',27,INK,True)
    for i,name in enumerate(('00   原片','10   只换像素','01   只换轨迹','11   两路转码')):
        text(470+i*275,246,name,23,MUTE,True,'mm')
    labels = ['OD   原写入，离散','SD   保强度，离散','SF    保强度，全连续']
    for i,(arm,c) in enumerate(zip(ARMS,COLORS)):
        y = 304+i*62
        text(56,y,labels[i],23,c,True)
        for j,k in enumerate(KEYS):
            at = 470+j*275
            r,f = (est[arm][m][k]['point'] for m in ['recall','fpr'])
            text(at-6,y,f'{100*r:.2f}%',28,c,True,'rm')
            text(at+3,y,f'/  {100*f:.2f}%',21,MUTE)
        line(55,y+30,1465,y+30)
    text(55,509,'02   相对原片的召回变化（百分点）',27,INK,True)
    text(1460,509,'圆点为均值，横线为 95% 配对重抽区间',21,MUTE,False,'rm')
    terms = ['pixel','trajectory','interaction','total']
    left = min(est[a]['recall'][k]['ci'][0]*100 for k in terms for a in ARMS)
    right = max(est[a]['recall'][k]['ci'][1]*100 for k in terms for a in ARMS)
    lo,hi = int(min(-5,left)//5)*5,int(max(5,right)//5+1)*5
    xy = lambda z:330+885*(z-lo)/(hi-lo)
    for t in range(lo,hi+1,5):
        x = xy(t)
        text(x,564,str(t),19,MUTE,False,'mm')
        line(x,587,x,909,GRID if t else MUTE,1 if t else 2)
    for i,(term,label) in enumerate(zip(terms,['仅像素  10−00','仅轨迹  01−00','两路交互','合计  11−00'])):
        y = 623+i*82
        text(56,y,label,23,INK,True)
        for j,(a,c) in enumerate(zip(ARMS,COLORS)):
            val = est[a]['recall'][term]
            yy = y+(j-1)*21
            l,r = (xy(z*100) for z in val['ci'])
            line(l,yy,r,yy,c,3)
            dot(xy(val['point']*100),yy,c)
            text(1265,yy,f'{a}  {val["point"]*100:+.2f}',19,c,True)
    line(55,923,1465,923)
    text(55,953,'像素：五路帧间变化。轨迹：两路冻结 X-CLIP 局部特征。交互 = 合计 − 仅像素 − 仅轨迹。',21,MUTE)
    text(55,988,'仅用开发集。10 和 01 为同片缓存拼接，用于定位模型敏感性；11 为实验室 H.264 CRF 32。',20,MUTE)
    im.resize((1520,1020),Image.Resampling.LANCZOS).save(HERE/'channel_swap.png')


if __name__=='__main__':
    main()
