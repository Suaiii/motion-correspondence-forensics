"""Reproduce the two renditions per asset audit before admitting one stable key."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

from base import check, source, sha

cv2.setNumThreads(1)


def decode(item, stride):
    check(sha(item['path']) == item['expected_sha256'], 'media changed')
    with av.open(item['path']) as c:
        stream=c.streams.video[0]
        stream.thread_count=1
        return np.stack([cv2.resize(f.to_ndarray(format='gray'), (64,40),
                                    interpolation=cv2.INTER_AREA).astype(np.int16)
                         for i,f in enumerate(c.decode(stream)) if i % stride == 0])


def distance(pair):
    first,second=pair
    a,b=decode(first,1),decode(second,4)
    check(a.shape==b.shape==(16,40,64),'alignment')
    errors=np.abs(a-b).mean((1,2))
    return errors.mean(),errors.max(),np.abs(a-b[::-1]).mean()


def review(components, docs, reports):
    survey={r['sample_id']:r for r in reports}
    pairs=[]
    keep={}
    for group in components:
        members=group['sample_ids']
        names={source(docs[key]) for key in members}
        if 'Lavie' not in names:
            continue
        check(names=={'Lavie'} and len(members)==2, 'unresolved component')
        a,b=sorted(members,key=lambda k:survey[k]['count'])
        formats=[tuple(survey[k][x] for x in ('width','height','fps','count')) for k in [a,b]]
        check(formats==[(512,320,'8/1',16),(512,320,'24/1',61)],'rendition format')
        numbers=[int(Path(docs[k]['path']).stem.split('_')[-1]) for k in [a,b]]
        check(numbers[0]-numbers[1]==700,'asset index mismatch')
        pairs.append((docs[a],docs[b]))
        keep[min(members)]=group['component_id']
    check(len(pairs)==len(keep)==700, 'incomplete paired pool')
    with ProcessPoolExecutor(7) as workers:
        differences=np.asarray(list(workers.map(distance,pairs)))
    # Descriptive only: no asset is selected by motion, label confidence or model score.
    metrics=dict(n=len(pairs),representative_fps=Counter(survey[k]['fps'] for k in keep),
                 order=['mean_mae','max_frame_mae','reverse_mean_mae'],
                 quantiles=[0,50,95,99,100],
                 values=np.percentile(differences,[0,50,95,99,100],axis=0).tolist(),
                 forward_closer=int((differences[:,0]<differences[:,2]).sum()))
    return keep,metrics
