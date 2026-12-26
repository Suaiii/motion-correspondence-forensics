"""Check upstream K400 identity overlap, without inspecting new video or changing splits."""
from collections import Counter,defaultdict
import csv
import re
from material import ROOT,DATA,COHORT,CONFIG,CLEAN,records,check,free,pin,read,sha,snapshot

PUBLIC_WEIGHT='b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e'


def main():
    free(ROOT)
    version=snapshot()
    project=ROOT.parents[1]
    doc=project/'data/genvideo_n3_20261201/upstream/k400_train_annotations.csv'
    src=project/CONFIG['source']
    clean=read(DATA/'clean.ready.json')
    check(sha(src)==CONFIG['source_sha256'] and sha(DATA/'cohort.jsonl')==COHORT and
          clean['sha256']==CLEAN and clean['weights']==PUBLIC_WEIGHT,'experiment identity')
    keys=set()
    split_counts=Counter()
    with doc.open() as f:
        for x in csv.DictReader(f):
            split_counts[x['split']]+=1
            if x['split']=='train':
                keys.add((x['youtube_id'],int(x['time_start']),int(x['time_end'])))
    check(len(keys)>100000,'wrong annotations')
    videos={x[0] for x in keys}
    chosen={x['sample_id']:x for x in records(DATA/'cohort.jsonl') if x['real_source']==CONFIG['real']}
    out=defaultdict(Counter)
    matches=defaultdict(set)
    for row in records(src):
        sid=row['sample_id']
        if sid not in chosen:
            continue
        sel=chosen[sid]
        check(row['label']==sel['label']==0 and row['expected_sha256']==sel['expected_sha256'], 'identity')
        part=sel['split']
        out[part]['n']+=1
        found=set(re.findall(r'(?:^|/)([a-zA-Z0-9_-]{11})[_-]([0-9]{6})[_-]([0-9]{6})(?=[^0-9]|$)',
                             '/'+str(row)))
        if len(found)!=1:
            out[part]['ambiguous_or_absent_id']+=1
            continue
        vid,a,b=found.pop()
        matches[part].add(vid)
        out[part]['video_in_upstream_train']+=int(vid in videos)
        out[part]['exact_segment_in_upstream_train']+=int((vid,int(a),int(b)) in keys)
    check(len(chosen)==sum(x['n'] for x in out.values())==9000, 'not all K400 rows checked')
    overlap={a+':'+b:len(matches[a]&matches[b]) for a in matches for b in matches if a<b}
    check(not any(overlap.values()),'same real video across our splits')
    result=dict(verified=True,commit=version['commit'],cohort=COHORT,weights=PUBLIC_WEIGHT,
                csv=doc.relative_to(project).as_posix(),csv_sha256=sha(doc),annotations=split_counts,
                counts=out,unique_ids={k:len(v) for k,v in matches.items()},between_splits=overlap,
                scope='upstream training roster only; per-example use by the X-CLIP producer is unknown')
    pin(ROOT/'control/exposure.json',result)
    print(result)


if __name__=='__main__':
    main()
