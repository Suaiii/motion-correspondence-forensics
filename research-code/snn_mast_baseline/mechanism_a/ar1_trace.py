"""Observe matched stages without altering the frozen forward pass."""
from contextlib import ExitStack
from unittest.mock import patch

import torch


def pair_measure(clean, changed, channels=False):
    if channels:
        clean, changed = (x.transpose(1, 2).flatten(2) for x in (clean, changed))
    else:
        clean, changed = (x.flatten(1) for x in (clean, changed))
    return ((changed-clean).abs().mean(-1), clean.square().mean(-1).sqrt(),
            changed.square().mean(-1).sqrt())


def collect(model, inputs):
    values, stages = [], {}
    original = model.activate
    def activation(value):
        output = original(value)
        values.append((value, output))
        return output
    def record(key, tuple_output=False):
        def callback(_module,_args,out):
            stages[key]=out[0] if tuple_output else out
        return callback
    with ExitStack() as stack:
        stack.enter_context(patch.object(model,'activate',activation))
        for name, layer, pair in (
            ('projection', model.channel_norm, False), ('fusion', model.fusion, False),
            *((f'block{i+1}', layer, True) for i,layer in enumerate(model.blocks)),
        ):
            hook=layer.register_forward_hook(record(name,pair))
            stack.callback(hook.remove)
        temporal, meta=model.temporal_features(inputs,diagnostics=True)
        stages.update(gate=meta['gate'],readout=temporal)
        score=model.auxiliary_head(temporal).flatten()
    for i in range(8):
        stages[f'mem_t{i}'], stages[f'input_t{i}'] = values[i]
    tags=('q','k','v','attn','mlp1','mlp2')
    if len(values)!=8+len(model.blocks)*len(tags):
        raise RuntimeError('Unexpected frozen activation trace')
    for i, (_,out) in enumerate(values[8:]):
        block, site=divmod(i,len(tags))
        stages[f'activation_b{block+1}_{tags[site]}']=out
    return score, stages


def traced(model, clean, changed):
    _, a=collect(model,clean)
    logit, b=collect(model,changed)
    result={}
    batch=len(clean)
    for key, old in a.items():
        new=b[key]
        delta,rms,view_rms=pair_measure(old.reshape(batch,-1),new.reshape(batch,-1))
        result[key+'_mae']=delta.cpu().numpy()
        result[key+'_rms']=rms.cpu().numpy()
        result[key+'_view_rms']=view_rms.cpu().numpy()
        if key.startswith(('input_t','activation_')):
            x,y=(z.reshape(batch,-1) for z in (old,new))
            result[key+'_nonzero']=(y!=0).float().mean(-1).cpu().numpy()
            if model.discrete:
                result[key+'_flip']=(x!=y).float().mean(-1).cpu().numpy()
                for level in range(5):
                    result[f'{key}_level{level}']=(y==level/4).float().mean(-1).cpu().numpy()
    delta,rms,view_rms=pair_measure(clean,changed,channels=True)
    result['operator_mae']=delta.cpu().numpy()
    result['operator_rms']=rms.cpu().numpy()
    result['operator_view_rms']=view_rms.cpu().numpy()
    return logit, result
