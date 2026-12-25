"""Export an offline, aggregate-only source comparison. No network or third-party JS."""
import csv
import json
from pathlib import Path
import sys

from tables import ARMS, CONFIG, HELD, SEEDS, ROOT, load, verify


def export(stage):
    seal = load(stage+'_receipt')
    table = verify(stage+'_means',seal['files']['means'])
    refs = verify('references_references',seal['files']['references'])
    cols = ('recall','eq','auc','fpr','no_sora')
    groups = [*HELD,CONFIG['seen'],CONFIG['mixed']]
    views = ['clean_crf32','crf32','clean_scale','scale320','scale480']
    numbers, records = {}, {}
    for v in views:
        source = refs[v]['semantic']['source']
        numbers[v] = [source[k]['n'] for k in [CONFIG['real'],*groups]]
        for arm in ['semantic','statistics',*seal['arms']]:
            for kind in (['raw','fusion'] if arm in ARMS else ['raw']):
                z = table[v][arm][kind] if arm in ARMS else refs[v][arm]
                code = arm + ('+' if kind=='fusion' else '')
                fields = [z[k] for k in cols]
                fields += [z['source'][k] if arm in ARMS else z['source'][k]['rate'] for k in groups]
                records.setdefault(code,{})[v] = [round(x*100,9) for x in fields]
    for v in views[1:]:
        assert numbers[v] == numbers[views[0] if v=='crf32' else views[2]]
    counts, ranking, intervals = {}, {}, {}
    if stage == 'full':
        assert load('compare')['verified']
        with (ROOT/'source_counts.csv').open() as f:
            for row in csv.DictReader(f):
                view = row['view']
                if view not in views:
                    continue
                code = row['arm'] + ('+' if row['score']=='fusion' else '')
                if row['seed']=='REF':
                    code = code.lower()
                hits = [int(row['false_positives']),*[int(row[k+'_hits']) for k in groups]]
                counts.setdefault(code,{}).setdefault(view,[]).append((row['seed'],hits))
        scale = load('scale_counts')
        assert scale['verified'] and scale['seeds']==SEEDS
        assert scale['parent']==json.loads((ROOT/'full_receipt.json').read_bytes())['cloud_sha256']
        for code, views_data in counts.items():
            ranking[code] = {}
            groups_order = [CONFIG['real'],*groups]
            assert [scale['counts'][g] for g in groups_order] == numbers['clean_scale']
            if code in refs['clean_scale']:
                stats = refs['clean_scale'][code]['source']
                views_data['clean_scale'] = [('REF',[stats[g]['hits'] for g in groups_order])]
            else:
                key = code[:-1]+'/fusion' if code.endswith('+') else code+'/raw'
                stats = scale['positive'][key]
                views_data['clean_scale'] = [(str(s),[stats[g][j] for g in groups_order])
                                             for j,s in enumerate(SEEDS)]
            assert set(views_data)==set(views)
            for v, cells in views_data.items():
                values = refs[v][code]['source'] if code in refs[v] else scale['ranking'][key][v]
                panel = ranking[code][v] = {
                    field:[round(values[g][field]*100,9) for g in groups] for field in ('equal','auc')
                }
                for i, field in enumerate(('equal','auc'),1):
                    assert abs(sum(panel[field][:9])/9-records[code][v][i]) < 1e-6
                ordered = sorted(cells)
                assert [z[0] for z in ordered] == (['REF'] if code in refs[v] else list(map(str,SEEDS)))
                views_data[v] = [z[1] for z in ordered]
                rate = [sum(x)/len(x)/n*100 for x,n in zip(zip(*views_data[v]),numbers[v])]
                baseline = records[code][v]
                assert max(abs(p-q) for p,q in zip(rate,[baseline[3],*baseline[5:]]))<1e-6
        assert set(counts)==set(records)
        receipt = load('score_receipt')
        assert receipt['verified'] and receipt['draws']==CONFIG['resamples']==4000
        for kind,suffix in (('raw',''),('fusion','+')):
            scored = verify('score_'+kind,receipt['files'][kind])
            for label, panels in scored.items():
                if '-' not in label:
                    continue
                first,second = (k+suffix for k in label.split('-'))
                series = intervals[first+'/'+second] = []
                for pos,stat in ((0,'recall'),(3,'fpr')):
                    d0, dp = [records[first][v][pos]-records[second][v][pos]
                              for v in ('clean_crf32','crf32')]
                    for v,diff in zip(('clean','crf32','crf32_minus_clean'),(d0,dp,dp-d0)):
                        z = panels[v][stat]
                        assert abs(diff-z['point']*100)<1e-6
                        series.append([round(x*100,9) for x in
                                       (z['point'],*z['frozen'],*z['recalibrated'],*z['seed'])])
    return dict(models=records, counts=counts, ranking=ranking, intervals=intervals,
                n=numbers, groups=groups, seeds=SEEDS,
                stage=stage, run=CONFIG['run'].split('/')[-1], ref=seal['files']['means'])


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>转码后的检出与误报 · SNN 取证实验</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142e40;background:#f6f7f5;font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1220px;margin:auto;padding:36px 36px 60px}h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.03em}
h2{font-size:20px;margin-top:22px}.eyebrow{font-size:13px;font-weight:650;color:#10675c;letter-spacing:1px}
small,.muted,label,footer{font-size:13px;color:#516877}footer{margin-top:24px;overflow-wrap:anywhere}
nav{margin:24px 0 14px;display:flex;flex-wrap:wrap;gap:8px}button,select{font:inherit;border:1px solid #c6d3d8;border-radius:6px;padding:7px 12px;color:inherit;background:white}
button{cursor:pointer;font-size:14px}button:hover,select:hover{border-color:#126d63}
button[aria-pressed=true]{background:#123d47;color:white;border-color:#123d47}
.controls{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}select{width:100%;margin-top:4px;padding:10px;font-size:15px}
.wrap{background:white;border:1px solid #dfe6e9;border-radius:10px;overflow:auto;margin-top:12px}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #e6ebed;padding:8px 14px}
th{font-size:13px;font-weight:600;background:#edf2f2}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#f8faf9}
tbody tr:last-child>*{border-bottom:0}tbody tr:hover td{background-color:#f6faf8}tr.line td{border-top:2px solid #aec1c9}
.up{color:#006d59}.down{color:#a5361e}.muted{margin:8px 0}.legend{font-size:13px;color:#516877;margin:16px 0}
.bar{min-width:132px}.bar span{display:inline-block;width:100%;padding:0 6px;border-radius:3px}
.bar .up{background:linear-gradient(to right,#dbf1eb var(--rate),transparent var(--rate))}
.bar .down{background:linear-gradient(to right,#fde8e1 var(--rate),transparent var(--rate))}
details{margin-top:16px}summary{cursor:pointer;font-weight:550;padding:4px 0}
#summary{font-size:17px;margin:17px 0 8px}#summary strong{font-weight:650}small{display:block}
@media(max-width:720px){main{padding:18px 12px}.controls{grid-template-columns:1fr}td,th{padding:8px 10px}.bar{min-width:100px}}
@media print{body{background:white}main{padding:0}nav{display:none}.wrap{overflow:visible}table{font-size:12px}th,td{padding:5px}}
</style><main>
<div class="eyebrow">视频取证研究　 /　 2026.12.25　 /　 已暴露开发集</div>
<h1>同一批视频经过处理，判决变了多少？</h1>
<p class="muted">K400 真片与 Pika 生成片各 6,000 条训练。阈值只用另 1,000 条原片真视频校准，目标误报率 5%。</p>
<nav id="presets" aria-label="常用对照"></nav>
<section class="controls">
<label>模型 A<select id="a"></select></label>
<label>参照 B<select id="b"></select></label>
<label>同片处理<select id="v"><option value="crf32">H.264 · CRF 32</option><option value="scale320">短边 320 后回到 224</option><option value="scale480">短边 480 后回到 224</option></select></label>
</section>
<p id="summary" aria-live="polite"></p>
<p id="scope" class="muted"></p>
<div class="wrap"><table aria-label="同片比较"><thead id="top"></thead><tbody id="metrics"></tbody></table></div>
<p class="muted">差值均为 A 减 B，变化列为处理后差值减原片差值，单位为百分点。误报越低越好，其余指标越高越好。等误报召回只作排序诊断。</p>
<details id="paired" hidden><summary>看三个种子是否一致 · 95% 配对区间</summary>
<div class="wrap"><table aria-label="同片差值与区间"><thead id="cap"></thead><tbody id="ranges"></tbody></table></div>
<p class="muted">单位：百分点。4,000 次按来源内的祖先和整组种子重抽。左侧区间沿用原片校准阈值；右侧再重抽原片校准真片。两者均不使用转码片定阈值。只描述已选九源与三个种子的开发不确定性。</p></details>
<h2>逐来源比较</h2>
<label id="metriclabel">指标<select id="metric" style="max-width:290px;margin-left:10px">
<option value="fixed">固定阈值召回</option><option value="equal">等 5% 误报召回（诊断）</option>
<option value="auc">AUROC（%）</option></select></label>
<p class="muted">时序与融合取三个种子的平均，语义与统计各拟合一次。九个具名未见来源等权，Pika 和 WildScrape 单列。</p>
<div class="wrap"><table aria-label="逐来源"><thead id="title"></thead><tbody id="sources"></tbody></table></div>
<details id="more"><summary>查看固定阈值下的命中与误报数 · 依次为种子 17、29、43</summary>
<p class="muted">每个数的分母都是该行视频数。语义头和统计头各拟合一次。不同种子的命中不能相加当作独立视频。</p>
<div class="wrap"><table aria-label="分子与分母"><thead id="ctitle"></thead><tbody id="counts"></tbody></table></div></details>
<details><summary>输入、神经元与结果边界</summary>
<p class="legend">时序单路 = 五路像素变化和两路局部 X-CLIP 轨迹 → 输入编码 → 主干 → 门图统计与 EMA → 真假分数。
O 原软阈值，S 保留相对强度，T 在 S 上加入历史参照。D 输入和八块离散，C 输入连续但块内仍放电，F 全连续。三列均有输入积分。
AN 采用 O 和稠密时空注意力。加号表示与全局语义头标准化后等权融合并另定阈值。</p>
<p class="legend">原片与处理片始终按同一组 ID 比较。真片在本轮三种划分之间互斥，但来自 X-CLIP 上游 K400 训练名单。九个来源不等于九个独立数据集。此处是开发点估计，不能据此认定因果、统计显著或真实平台效果。</p></details>
<footer id="seal"></footer></main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id);
const tags={semantic:'全局语义',statistics:'七路统计',OD:'原写入 · 离散',OC:'原写入 · 连续输入',SD:'保强度 · 离散',SC:'保强度 · 连续输入',TD:'加历史 · 离散',TC:'加历史 · 连续输入',SF:'保强度 · 全连续',TF:'加历史 · 全连续',AN:'原写入 · 稠密'};
function short(k){return ['semantic','statistics'].includes(k)?tags[k]:k}
function name(k){return k.endsWith('+')?k.slice(0,-1)+' + 全局语义':(k.length==2?k+'　':'')+tags[k]}
const presets=[['静态写入','SD','OD'],['历史参照','TD','SD'],['输入放电','TD','TC'],['全连续','TD','TF'],['稠密参考','OD','AN'],['语义融合','SD+','semantic'],['统计读出','OD','statistics']];
const row=(values,cls='',col='td')=>'<tr class="'+cls+'">'+values.map(x=>'<'+col+'>'+x+'</'+col+'>').join('')+'</tr>';
const perc=n=>n.toFixed(2)+'%';
const pp=n=>Math.abs(n)<.005?'0.00':(n>0?'+':'−')+Math.abs(n).toFixed(2);
const delta=(n,reverse=false)=>'<div class="bar"><span class="'+(Math.abs(n)<.005?'':((n>0)!==reverse?'up':'down'))+'" style="--rate:'+Math.min(100,Math.abs(n)*4)+'%">'+pp(n)+'</span></div>';
function update(){
 const a=$('a').value,b=$('b').value,v=$('v').value,o=v=='crf32'?'clean_crf32':'clean_scale';
 const x=data.models[a], y=data.models[b], n=data.n[v], c=data.counts;
 const a0=x[o], ap=x[v], b0=y[o], bp=y[v], left=short(a), right=short(b);
 const compare=(u,w,r,s,rev=false)=>[perc(u),perc(w),delta(u-w,rev),perc(r),perc(s),delta(r-s,rev),delta(r-s-u+w,rev)];
 const calc=(k,rev=false)=>compare(a0[k],b0[k],ap[k],bp[k],rev);
 $('metriclabel').hidden=!c[a];
 const metric=$('metric').value, rank=data.ranking;
 const src=i=>metric==='fixed'?calc(5+i):compare(rank[a][o][metric][i],rank[b][o][metric][i],rank[a][v][metric][i],rank[b][v][metric][i]);
 const titles=['原片 '+left,'原片 '+right,'原片差','处理 '+left,'处理 '+right,'处理差','差值变化'];
 $('top').innerHTML=row(['指标',...titles],'','th');
 $('title').innerHTML=row(['来源','样本数',...titles],'','th');
 $('scope').textContent='同片比较：'+n[0].toLocaleString('zh')+' 条真片，'+n.slice(1,10).reduce((a,b)=>a+b).toLocaleString('zh')+' 条未见生成片。'+(v=='crf32'?'混合组剔除 13 条奇尺寸，九个具名来源全部保留。':'缩放只比较同一子集与同窗原片。');
 $('summary').innerHTML=`处理后，${left} 相对 ${right} 的九源召回差为 <strong>${pp(ap[0]-bp[0])}</strong> 个百分点，实际误报差为 <strong>${pp(ap[3]-bp[3])}</strong> 个百分点。`;
 $('metrics').innerHTML=['九源召回','等 5% 误报召回','宏 AUROC（%）','实际误报','去 Sora 召回'].map((m,i)=>row([m,...calc(i,i==3)])).join('');
 const direct=data.intervals[a+'/'+b], interval=direct||data.intervals[b+'/'+a];
 $('paired').hidden=v!=='crf32'||!interval;
 if(!$('paired').hidden){
  $('cap').innerHTML=row(['A 减 B','差值','冻结校准','重抽校准','种子 17','种子 29','种子 43'],'','th');
  $('ranges').innerHTML=interval.map(([z,lo,hi,l2,h2,...seeds],j)=>{
   const label=(j<3?'召回':'误报')+' · '+['原片','转码','差值变化'][j%3];
   const sign=direct?1:-1, band=(l,h)=>'['+pp(direct?l:-h)+', '+pp(direct?h:-l)+']';
   return row([label,pp(sign*z),band(lo,hi),band(l2,h2),...seeds.map(x=>pp(sign*x))],j==3?'line':'');
  }).join('');
 }
 $('sources').innerHTML=data.groups.map((g,i)=>row([i==9?'Pika · 已见':i==10?'WildScrape · 混合':g,n[i+1],...src(i)],i==9?'line':'')).join('');
 $('more').hidden=!c[a];
 if(c[a]){
  $('ctitle').innerHTML=row(['来源','样本数',titles[0],titles[1],titles[3],titles[4]],'','th');
  $('counts').innerHTML=['K400 · 误报',...data.groups].map((g,j)=>row([g,n[j],...[c[a][o],c[b][o],c[a][v],c[b][v]].map(items=>items.map(ix=>ix[j]).join(' / '))])).join('');
 }
 document.querySelectorAll('button').forEach(t=>t.setAttribute('aria-pressed',String(t.dataset.l==a&&t.dataset.r==b)));
}
$('metric').onchange=update;
for(const id of ['a','b','v']){
 if(id!='v') $(id).innerHTML=Object.keys(data.models).map(k=>`<option value="${k}">${name(k)}</option>`).join('');
 $(id).onchange=update;
}
for(const [title,l,r] of presets){
 if(!data.models[l]||!data.models[r])continue;
 const t=document.createElement('button'); t.textContent=title;t.dataset.l=l;t.dataset.r=r;
 t.onclick=()=>{$('a').value=l;$('b').value=r;update()};$('presets').append(t);
}
$('seal').textContent=`${data.run}  /  ${data.stage}  /  均值表 SHA-256：${data.ref}`;
$('a').value='SD';$('b').value='OD';update();
</script></html>
"""


if __name__ == '__main__':
    result = export(sys.argv[1])
    out = Path(sys.argv[2])
    assert out.suffix=='.html'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(PAGE.replace('__DATA__',json.dumps(result,allow_nan=False,separators=(',',':'))),
                   encoding='utf8')
    print(out, out.stat().st_size)
