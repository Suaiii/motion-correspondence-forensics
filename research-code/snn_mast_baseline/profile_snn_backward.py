"""Profile the registered FP32 i1d1 update; retain operator-level CUDA timing."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from p08_followup import inputs, write_json
from p08_throughput import groups
from run import digest
from train_temporal import make_scoring_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('commit')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(2)
    with Path(cfg['gpu_lock']).open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = perf_counter()
        data, _ = inputs(cfg)
        load_seconds = perf_counter()-started
        train = torch.tensor([i for i, r in enumerate(data['rows']) if r['split']=='train'])
        labels = torch.tensor([r['label'] for r in data['rows']], dtype=torch.float32)
        torch.manual_seed(cfg['seed'])
        model = make_scoring_model('i1d1', data, cfg['scale']).cuda()
        optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=.01)
        batches = groups(train, cfg['seed'])

        def update(batch):
            optim.zero_grad(set_to_none=True)
            for micro in batch.split(8):
                with record_function('p08/transfer'):
                    x,y = data['residual'][micro].cuda(),labels[micro].cuda()
                with record_function('p08/forward'):
                    temporal, activity = model.temporal_features(x, block_rates=True)
                    probe = activity['block_nonzero'].sum(0)
                    loss = F.binary_cross_entropy_with_logits(model.auxiliary_head(temporal).flatten(), y,
                                                             reduction='sum')/len(batch)
                with record_function('p08/backward'):
                    loss.backward()
            with record_function('p08/optimizer'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optim.step()
            if not torch.isfinite(loss) or not probe.isfinite().all(): raise FloatingPointError('nonfinite update')

        for _ in range(cfg['warmup']): update(next(batches))
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as profiler:
            for _ in range(cfg['profile_updates']): update(next(batches))
            torch.cuda.synchronize()
        events = profiler.key_averages()
        hot = sorted(events, key=lambda e:e.self_device_time_total,reverse=True)[:30]
        selected = [e for e in events if e.key.startswith('p08/') or e.key in
                    ('MultispikeBackward','BmmBackward0','NativeLayerNormBackward0','AddmmBackward0',
                     'NativeBatchNormBackward0','NativeGroupNormBackward0','ConvolutionBackward0', 'MmBackward0')]
        args.output.mkdir(parents=True,exist_ok=False)
        profiler.export_chrome_trace(str(args.output/'profile.trace.json'))
        def entry(e): return dict(operator=e.key,calls=e.count,cuda_total_us=e.device_time_total,self_cuda_us=e.self_device_time_total,
                                  self_cpu_us=e.self_cpu_time_total)
        write_json(args.output/'summary.json', dict(code_commit=args.commit,config_sha256=digest(args.config),
            cache_load_seconds=load_seconds,profile_updates=cfg['profile_updates'],
            elapsed_seconds=perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated(),
            breakdown=[entry(e) for e in selected],top_self_cuda=[entry(e) for e in hot]))


if __name__=='__main__': main()
