"""Frozen B4 identities and deterministic paired training schedules."""

from collections import Counter
import hashlib
from pathlib import Path
import shutil

from b3_data import DOCS, frozen_inputs, tensor_sha
from readout import HELPER, load_config, read_json, require, sha
import numpy as np
import torch

DIRECTIONS = {'H': 'HunyuanVideo', 'W': 'Wan2.1'}
DEV = 'development_test'


def context(root, reserve=0):
    path = root / DOCS / 'B4_CONFIG.json'
    cfg = read_json(path)
    contract = path.with_name('B4_CONTRACT.json')
    require(sha(contract) == cfg['contract_sha256'], 'Control contract digest')
    cfg.update(read_json(contract))
    require(root.resolve() == Path(cfg['run']).resolve(), 'Unexpected B4 output root')
    free = shutil.disk_usage(root).free
    require(free >= cfg['minimum_free_bytes'] + cfg['a_reserve_bytes'] + reserve,
            f'B4 disk headroom exhausted ({free} bytes). Stop and report.')
    return cfg, dict(commit=(root / 'commit').read_text().strip(), config_sha256=sha(path))


def inputs(root, cfg):
    panel = load_config(root / DOCS / 'B1_PANELS_CONFIG.json')
    require(panel['roles'] == cfg['role_order'] and panel['seeds'] == cfg['seeds']
            and panel['cache_sha256'] == cfg['cache_sha256']
            and panel['shared_tool_sha256'] == cfg['helper_sha256'] == sha(HELPER)
            and panel['panels']['reference_sha256'] == cfg['panel_reference_sha256'], 'B4 input configuration')
    frozen, identities, masks, evidence = frozen_inputs(root, cfg)
    require(evidence == cfg['source_index'], 'Unexpected panel receipts')
    require(frozen['residual'].shape == (4597, 8, 7, 14, 14)
            and frozen['residual'].dtype == torch.float32 and frozen['residual'].isfinite().all()
            and frozen['source']['exact_grid'] and frozen['source']['xclip_weight_sha256'] == cfg['xclip_sha256'],
            'Seven-channel original cache contract')
    indices, role_order, _ = identities
    layouts = {name: indices[DEV][role_order[DEV][:, mask]] for name, mask in masks.items()}
    for name, layout in layouts.items():
        for columns in layout.T:
            rows = [frozen['rows'][i] for i in columns]
            require([row['archive_role'] for row in rows] == cfg['role_order']
                    and len({row['ancestor_id'] for row in rows}) == 1, f'Panel identity: {name}')
    return frozen, indices, layouts, evidence


def rng(cfg, seed, *keys):
    key = '|'.join(map(str, (cfg['schedule_salt'], seed, *keys))).encode()
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))


def schedule(cfg, recipe, rows, seed, direction):
    roles = ('real', DIRECTIONS[direction])
    pools = {role: torch.tensor(sorted(
        (i for i, row in enumerate(rows) if row['split'] == 'train' and row['archive_role'] == role),
        key=lambda i: rows[i]['ancestor_id'])) for role in roles}
    require(all(len(pool) == cfg['training_ancestors'] for pool in pools.values()), 'Single-generator training pool')
    require([rows[i]['ancestor_id'] for i in pools['real']] == [rows[i]['ancestor_id'] for i in pools[roles[1]]],
            'Training ancestors differ by role')
    streams = {}
    for role, pool in pools.items():
        generator = rng(cfg, seed, role, 'order')
        passes = (cfg['visits_per_role'] + len(pool) - 1) // len(pool)
        stream = torch.cat([pool[torch.randperm(len(pool), generator=generator)] for _ in range(passes)])
        streams[role] = stream[:cfg['visits_per_role']].tolist()
    alternate = {}
    for role, stream in streams.items():
        frequency = Counter(stream)
        odd = sorted(index for index in frequency if frequency[index] % 2)
        generator = rng(cfg, seed, role, 'view')
        odd_starts = {odd[i] for i in torch.randperm(len(odd), generator=generator)[:len(odd)//2].tolist()}
        prefer_s = {index: bool(torch.randint(2, (), generator=generator)) for index in sorted(frequency)}
        prefer_s.update({index: index in odd_starts for index in odd})
        schedule = []
        for index in stream:
            schedule.append(prefer_s[index])
            prefer_s[index] = not prefer_s[index]
        require(sum(schedule) * 2 == len(stream), 'Alternate view role balance')
        alternate[role] = schedule
    batches, views, position = [], [], [0, 0]
    tails = 0
    mix = rng(cfg, seed, 'slots')
    for step in range(1, cfg['steps'] + 1):
        sizes = [32, 32]
        if step % cfg['tail_period'] == 0:
            sizes = [22 + tails % 2, 23 - tails % 2]
            tails += 1
        ids, flags = [], []
        for r, role in enumerate(roles):
            a, b = position[r], position[r] + sizes[r]
            ids.extend(streams[role][a:b])
            flags.extend(alternate[role][a:b])
            position[r] = b
        permutation = torch.randperm(len(ids), generator=mix)
        batches.append(torch.tensor(ids, dtype=torch.int64)[permutation])
        views.append(torch.tensor(flags, dtype=torch.bool)[permutation])
    require(tails == cfg['tail_batches'] and Counter(map(len, batches)) ==
            {cfg['full_batch_size']: cfg['full_batches'], cfg['tail_size']: cfg['tail_batches']}
            and sum(position) == cfg['visits'] and position == [cfg['visits_per_role']] * 2, 'Visit contract')
    ids, flags = torch.cat(batches).tolist(), torch.cat(views).tolist()
    visits = Counter(ids)
    s_visits = Counter(index for index, flag in zip(ids, flags, strict=True) if flag)
    require(len(visits) == 798 and all(abs(count - 2*s_visits[index]) <= 1
            for index, count in visits.items()), 'Per-clip view balance')
    require(all(rows[index]['archive_role'] in roles and rows[index]['split'] == 'train' for index in visits),
            'Unexpected training role or split')
    optimizer = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=recipe['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'])
    old_boundaries = list(range(cfg['original_lr_period'], cfg['original_updates'], cfg['original_lr_period']))
    boundaries = [(boundary * cfg['steps'] + cfg['original_updates'] - 1) // cfg['original_updates']
                  for boundary in old_boundaries]
    lrs = []
    for step in range(1, cfg['steps'] + 1):
        lrs.append(optimizer.param_groups[0]['lr'])
        if step in boundaries:
            optimizer.step()
            scheduler.step()
    evidence = dict(order_sha256=tensor_sha(torch.cat(batches)), views_sha256=tensor_sha(torch.cat(views)),
                    lr_sha256=hashlib.sha256(np.asarray(lrs, dtype='<f8').tobytes()).hexdigest(),
                    lr_boundaries=boundaries, lr_segments=list(dict.fromkeys(lrs)), visits_by_row=dict(visits),
                    short_by_row=dict(s_visits), visits_by_role=dict(zip(roles, position, strict=True)),
                    short_by_role={role: sum(alternate[role]) for role in roles})
    return batches, views, lrs, evidence
