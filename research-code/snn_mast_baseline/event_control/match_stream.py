"""NumPy inference with only signed pulse messages crossing the temporal interface."""
import argparse
import json
from pathlib import Path
import numpy as np
import match_detector as detector

SHAPE = (8,7,14,14)
FIRST = np.array([1,1,1,1,2,1,2])
VALID = (np.arange(8)[:,None]>=FIRST)[:,:,None,None]


def transmit(raw):
    """Clocked signed differences, reset to the public midpoint at each clip."""
    n = detector.counts.spikes(raw).astype(np.int8)
    state = np.where(VALID,n,np.int8(8))
    return np.diff(state,axis=1,prepend=state[:,:1])


def receive(messages):
    """Decode from the clock and pulses alone; reject illegal events before casting."""
    x = np.asarray(messages)
    if x.ndim==4:
        x = x[None]
    if not len(x.shape) or x.shape[1:]!=SHAPE or len(x)==0 or x.dtype.kind!='i':
        raise ValueError('Expected signed integer messages [B,8,7,14,14]')
    if np.any(x[:,0]) or np.any(x[:,1,(4,6)]) or x.min() < -16 or x.max()>16:
        raise ValueError('Invalid pulse timing or magnitude')
    levels = 8+x.cumsum(1,dtype=np.int16)
    if levels.min()<0 or levels.max()>16:
        raise ValueError('Pulse train exceeds receiver range')
    return np.where(VALID,levels,0).astype(np.uint8)


def readout(levels):
    s = levels/16.
    blocks = [detector.counts.relations(s)]
    v = s[:,2:].reshape(len(s),6,7,196)
    centered = v-v.mean(-1,keepdims=True)
    for a in (centered,centered/np.sqrt(v.var(-1,keepdims=True)+.02**2)):
        history = []
        for i in range(1,6):
            w = 2.**np.arange(i)
            history.append(np.einsum('i,bich->bch',w/w.sum(),a[:,:i]))
        past = np.stack(history,1)
        innovation = a[:,1:]-past
        for ref in (innovation,past):
            data = (innovation@ref.swapaxes(-1,-2)/196.).reshape(len(s),5,49)
            blocks.extend((data.mean(1),data.std(1)))
    return np.column_stack(blocks)


def costs(arr):
    mag = np.abs(np.asarray(arr,dtype=np.int16).reshape(-1,*SHAPE))
    return {'nonzero':np.count_nonzero(mag,axis=(1,2,3,4)),
            'units':mag.sum(axis=(1,2,3,4)),
            'packets':((mag+3)//4).sum(axis=(1,2,3,4))}


def predict(messages,model,semantic_input=None):
    """Only the global branch may see a separate video vector."""
    if model['method']!='balance1/D_trace_rare' or model['operator']!='>':
        raise ValueError('Incompatible model')
    levels = receive(messages)
    out = dict(temporal=detector.score(readout(levels),model['temporal']))
    if semantic_input is not None:
        v = np.asarray(semantic_input,np.float64).reshape(-1,512)
        if len(v)!=len(levels):
            raise ValueError('Grid and video batch sizes differ')
        out['semantic'] = detector.score(v,model['semantic'])
        temp,sem = (model['calibration'][k] for k in ('temporal','semantic'))
        if min(temp[1],sem[1])<1e-6:
            raise ValueError('Invalid calibration scale')
        out['fusion'] = .5*((out['temporal']-temp[0])/temp[1]+(out['semantic']-sem[0])/sem[1])
    return out,dict(delta=costs(messages),absolute=costs(levels))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument('--video',type=Path,help='one local video')
    inp.add_argument('--npy',type=Path,help='one or more residual grids before encoding')
    inp.add_argument('--messages',type=Path,help='only signed integer pulses saved by --emit')
    parser.add_argument('--emit',type=Path,help='write one clip as a dense int8 .npy tensor, refuse overwrite')
    parser.add_argument('--checkpoint',type=Path,help='local X-CLIP directory (video only)')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--target',choices=['1','5'],default='5',help='calibration FPR in percent')
    args = parser.parse_args()
    model = json.loads(detector.WEIGHTS.read_bytes())
    sem = pts = None
    if args.video:
        if not args.checkpoint:
            parser.error('--video requires --checkpoint')
        inputs,sem,pts = detector.Video(args.checkpoint,args.device,model)(args.video)
    else:
        inputs = np.load(args.npy or args.messages,mmap_mode='r',allow_pickle=False)
        if inputs.ndim==4:
            inputs = inputs[None]
        if inputs.ndim!=5 or not len(inputs) or inputs.shape[1:]!=SHAPE:
            parser.error('expected a nonempty batch of [8,7,14,14] arrays')
    if args.emit and (len(inputs)!=1 or args.messages):
        parser.error('--emit requires one video or one raw grid')
    for start in range(0,len(inputs),64):
        batch = inputs[start:start+64]
        messages = batch if args.messages else transmit(batch)
        scores,counts = predict(messages,model,sem)
        if args.emit:
            with args.emit.open('xb') as handle:
                np.save(handle,messages[0],allow_pickle=False)
        for i in range(len(messages)):
            result = dict(index=start+i,pts=pts,calibration_target_pct=int(args.target))
            result['messages'] = {mode:{k:int(v[i]) for k,v in row.items()} for mode,row in counts.items()}
            for key,z in scores.items():
                cut = model['cuts'][key][0 if args.target=='5' else 1]
                result[key] = dict(score=float(z[i]),threshold=cut,flagged=bool(z[i]>cut))
            print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    cli()
