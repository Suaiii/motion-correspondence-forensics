"""Independent CPU reconstruction of the frozen A-line event-split results.

Reads the original calibration predictions and the sealed per-video A predictions.
It does not import or call the primary A analysis implementation.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  OMP_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')

from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'event_a'))
from common import REPO, ROOT, check, free, lock_new, pin, read, sha, snapshot


RECORD = REPO/'research/records/2026-12-26-snn-event-split'
SPEC = read(RECORD/'run.json')
OUT = ROOT.parent/SPEC['run']
PRIOR = ROOT.parent/SPEC['swap']
UPSTREAM_SPEC = read(REPO/'research/records/2026-12-25-snn-event-coding/run.json')
SEEDS = tuple(SPEC['seeds'])
ARMS = tuple(SPEC['arms'])
ORDER = tuple(SPEC['order'])
REUSED = {'000':'00', '110':'10', '001':'01', '111':'11'}
HELD = tuple(UPSTREAM_SPEC['unseen'])
REAL = UPSTREAM_SPEC['real']
DRAWS = SPEC['resamples']
METRIC_NAMES = ('recall', 'margin', 'fpr', 'real_margin')
OUTPUT_KEYS = ORDER + ('gap0', 'gap1', 'interaction0', 'interaction1', 'total')

PARENTS = {
    'control/full/receipt.json':
        '8e45297c79f4d511379c99097365a1f58575c14e8ae55b2b83170d397bdab0b2',
    'control/input_path/receipt.json':
        'adf5689e2009954a0fb3acbcfe4806e6cd1ed6adc9ad5e20102d0f423486c2e4',
    'control/motionfull/receipt.json':
        'c20bcaab194ed74fd66cd9f544260d587e4a476a0fc107735994925dc92649fd',
}


def source_rows(rows):
    """Return source-specific row indices, ordered by ancestor then sample ID."""
    grouped = {}
    for i, row in enumerate(rows):
        grouped.setdefault(source_name(row), []).append(i)
    for indices in grouped.values():
        indices.sort(key=lambda i: (rows[i]['ancestor_id'], rows[i]['sample_id']))
    return grouped


def source_name(row):
    return row['generator'] or row['real_source']


def check_cache(view, clean_rows=None, expected_sha=None):
    """Seal and load cache identities only; tensors are memory-mapped and never evaluated."""
    import torch
    from material import DATA
    path = DATA/(view+'.pt')
    ready = read(DATA/(view+'.ready.json'))
    full = read(ROOT/'control/full/receipt.json')
    check(ready['verified'] is True and ready['sha256'] == sha(path) ==
          full['views'][view] and (expected_sha is None or expected_sha == ready['sha256']),
          'cache seal '+view)
    archive = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    rows = archive['rows']
    check(type(rows) is list and len(rows) == ready['n'], 'cache rows '+view)
    index = {row['sample_id']: row for row in rows}
    check(len(index) == len(rows), 'duplicate IDs '+view)
    if clean_rows is not None:
        fields = ('sample_id','ancestor_id','expected_sha256','native_pts','split','label',
                  'generator','real_source')
        check(all(sid in clean_rows and
                  all(row[k] == clean_rows[sid][k] for k in fields)
                  for sid,row in index.items()), 'cache lineage '+view)
    return rows, index


def panel_inputs():
    """Rebuild the shared panel from four immutable cache row sets."""
    from material import CLEAN, COHORT, DATA, DEV, load_material
    # Keep this namespace local so source classification below is independently restated.
    code = snapshot()
    check(SPEC['type'] == 'exposed_development' and not SPEC['train_snn'] and
          not SPEC['refit_snn'] and SPEC['order'] == list(ORDER) and
          ORDER == ('000','100','010','110','001','101','011','111') and
          len(SEEDS) == len(set(SEEDS)) == 3 and ARMS == ('OD','SD','SF'),
          'A contract')
    check(SPEC['groups'] == {'structure':[0,1,2], 'difference':[3,4], 'trajectory':[5,6]} and
          SPEC['calibration'] == {'n':1000,'rank_desc':51,'operator':'>','std_ddof':0},
          'A feature/calibration contract')
    check(SPEC['n'] == 1207 and SPEC['held_n'] == 568 and SPEC['real_n'] == 512 and
          SPEC['resamples'] == 4000 and SPEC['rng'] == 2026122602 and
          SPEC['min_free_gib'] == 15, 'A sample/bootstrap contract')

    # These receipts bind the upstream cache set, channel-swap run and its independent
    # verification. They are checked before any local prediction is interpreted.
    for relative, expected in PARENTS.items():
        check(sha(ROOT/relative) == expected, 'upstream parent changed '+relative)
    prior_receipt_path = PRIOR/'receipt.json'
    prior_verification_path = PRIOR/'verification.json'
    prior_overlap_path = PRIOR/'overlap.json'
    check(sha(prior_receipt_path) == SPEC['swap_receipt'] and
          sha(prior_verification_path) == SPEC['swap_verification'] and
          sha(prior_overlap_path) == SPEC['swap_overlap'], 'channel-swap seals')
    prior = read(prior_receipt_path)
    verified = read(prior_verification_path)
    check(prior['verified'] and not prior['training'] and not prior['refit'] and
          prior['run'] == SPEC['swap'] and len(prior['endpoints']) == 9 and
          verified['verified'] and
          verified['files']['receipt'] == sha(prior_receipt_path),
          'channel-swap completion')
    check(all(sha(PRIOR/(k+'.json')) == h for k,h in verified['files'].items()),
          'channel-swap verification files')

    full = read(ROOT/'control/full/receipt.json')
    check(full['checked'] and full['views']['clean'] == CLEAN and
          full['reference_sha256'], 'full cache receipt')
    check(sha(DATA/'cohort.jsonl') == COHORT and sha(DATA/'clean.pt') == CLEAN,
          'clean cohort/cache')
    joined, _ = load_material()
    clean_rows, clean_idx = check_cache('clean', expected_sha=CLEAN)
    check(len(joined) == len(clean_idx) == 23557 and
          all(joined[sid]['ancestor_id'] == clean_idx[sid]['ancestor_id'] for sid in clean_idx),
          'clean joined rows')
    crf_rows, crf_idx = check_cache('crf32', clean_idx, full['views']['crf32'])
    scale320_rows, scale320_idx = check_cache('scale320', clean_idx, full['views']['scale320'])
    scale480_rows, scale480_idx = check_cache('scale480', clean_idx, full['views']['scale480'])
    check(scale320_idx.keys() == scale480_idx.keys(), 'scale view population')
    ids = sorted(set(scale320_idx) & set(scale480_idx) & set(crf_idx))
    check(len(ids) == SPEC['n'], 'reconstructed A panel size')

    identity = ('ancestor_id','expected_sha256','native_pts','split','label','generator','real_source')
    for sid in ids:
        clean = clean_idx[sid]
        check(clean['split'] == DEV and
              all(cache[sid][key] == clean[key] for cache in
                  (scale320_idx,scale480_idx,crf_idx) for key in identity),
              'panel media binding '+sid)
        check(crf_idx[sid]['render']['rendered_pts'] == clean['native_pts'],
              'CRF timestamp '+sid)

    ancestors = [clean_idx[sid]['ancestor_id'] for sid in ids]
    labels = [source_name(clean_idx[sid]) for sid in ids]
    counts = Counter(labels)
    expected_counts = {REAL:512, 'pika':64, 'WildScrape':63,
                       **{g:64 for g in HELD if g != 'Sora'}, 'Sora':56}
    check(counts == expected_counts and sum(counts[g] for g in HELD) == SPEC['held_n'],
          'panel source composition')
    panel = prior['panel']
    from cache import id_hash
    check(panel['panel'] == id_hash(ids) and panel['counts'] == counts and
          panel['motion_lte'] == SPEC['motion_lte'] and
          sum(source_name(clean_idx[sid]) == REAL and
              clean_idx[sid]['mean_motion'] <= SPEC['motion_lte'] for sid in ids) == panel['n_low'],
          'channel-swap panel identity')
    return code, clean_idx, crf_idx, ids, ancestors, labels, panel, prior


def old_scores(clean_idx, crf_idx, ids, ancestors, prior, receipt):
    """Recover thresholds from original calibration logits, not from new predictions."""
    from material import CLEAN, DEV
    values = np.empty((len(ids), len(SEEDS), len(ARMS), len(ORDER)), dtype=np.float64)
    thresholds = np.empty((len(SEEDS), len(ARMS)), dtype=np.float64)
    scales = np.empty_like(thresholds)
    panel_index = {sid:i for i,sid in enumerate(ids)}
    check(len(panel_index) == len(ids), 'duplicate panel IDs')
    expected_cal = sorted(sid for sid,row in clean_idx.items() if row['split'] == 'calibration')
    expected_clean = expected_cal + sorted(sid for sid,row in clean_idx.items() if row['split'] == DEV)
    expected_crf = sorted(crf_idx)
    check(len(expected_cal) == 1000 and len(expected_crf) == 10544,
          'calibration/transcode populations')

    for si,seed in enumerate(SEEDS):
        for ai,arm in enumerate(ARMS):
            tag = f'{seed}-{arm}'
            check(tag in prior['endpoints'] and tag in receipt['endpoints'], 'endpoint set '+tag)
            old_meta = prior['endpoints'][tag]
            endpoint = receipt['endpoints'][tag]
            model = endpoint['model']
            check(model == old_meta['model'] and endpoint['parent_sha256'] == old_meta['sha256'],
                  'frozen model identity '+tag)
            check(endpoint['sha256'] and sha(OUT/'predictions'/(tag+'.npz')) == endpoint['sha256'],
                  'A prediction seal '+tag)

            folder = ROOT/'train'/f'seed{seed}'/arm
            trained = read(folder/'trained.json')
            check(trained['verified'] and trained['identity']['seed'] == seed and
                  trained['identity']['arm'] == arm and
                  sha(folder/trained['file']) == trained['sha256'] == model['checkpoint'] and
                  trained['state_sha256'] == model['state'], 'checkpoint seal '+tag)
            original = {}
            for view, expected_ids in (('clean',expected_clean), ('crf32',expected_crf)):
                npz = folder/(view+'.npz')
                marker = read(folder/(view+'.ready.json'))
                check(marker['verified'] and marker['seed'] == seed and marker['arm'] == arm and
                      marker['view'] == view and marker['checkpoint_sha256'] == trained['sha256'] and
                      marker['state_sha256'] == trained['state_sha256'] and
                      marker['commit'] == trained['identity']['commit'] and
                      marker['steps'] == trained['steps'] and marker['n'] == len(expected_ids) and
                      marker['clean_sha256'] == CLEAN and
                      marker['cache_sha256'] == read(ROOT/'control/full/receipt.json')['views'][view] and
                      sha(npz) == marker['sha256'] == model['original']['00' if view == 'clean' else '11'],
                      ('old score seal',tag,view))
                with np.load(npz, allow_pickle=False) as z:
                    check(set(z.files) == {'sample_id','logit'} and
                          z['sample_id'].tolist() == expected_ids and
                          z['logit'].dtype == np.float32 and np.isfinite(z['logit']).all(),
                          ('old score order',tag,view))
                    original[view] = dict(zip(z['sample_id'].tolist(), z['logit'].astype(np.float64)))
            cal = np.asarray([original['clean'][sid] for sid in expected_cal], dtype=np.float64)
            check(len(cal) == 1000 and np.isfinite(cal).all(), 'calibration scores '+tag)
            cut = float(np.sort(cal)[::-1][SPEC['calibration']['rank_desc']-1])
            sd = float(cal.std(ddof=0))
            check(np.isfinite(sd) and sd > 0 and cut == model['threshold'] and sd == model['sd'],
                  'reconstructed frozen threshold/scale '+tag)
            thresholds[si,ai], scales[si,ai] = cut, sd
            for sid,j in panel_index.items():
                values[j,si,ai,ORDER.index('000')] = original['clean'][sid]
                values[j,si,ai,ORDER.index('111')] = original['crf32'][sid]

            pred_path = OUT/'predictions'/(tag+'.npz')
            parent_path = PRIOR/'predictions'/(tag+'.npz')
            check(sha(parent_path) == old_meta['sha256'], 'parent prediction seal '+tag)
            with np.load(parent_path, allow_pickle=False) as p, np.load(pred_path, allow_pickle=False) as z:
                check(set(p.files) == {'sample_id','ancestor_id','00','10','01','11'} and
                      np.array_equal(p['sample_id'], np.asarray(ids)) and
                      np.array_equal(p['ancestor_id'], np.asarray(ancestors)),
                      'channel-swap identity '+tag)
                check(set(z.files) == {'sample_id','ancestor_id',*ORDER} and
                      z['sample_id'].tolist() == ids and z['ancestor_id'].tolist() == ancestors,
                      'A prediction identity '+tag)
                for new,old in REUSED.items():
                    check(np.array_equal(z[new],p[old]), ('reused point changed',tag,new))
                for ki,key in enumerate(ORDER):
                    col = z[key]
                    check(col.dtype == np.float32 and col.shape == (len(ids),) and
                          np.isfinite(col).all(), ('A finite score',tag,key))
                    values[:,si,ai,ki] = col.astype(np.float64)
                check(np.array_equal(z['000'], np.asarray(
                          [original['clean'][sid] for sid in ids], dtype=np.float32)) and
                      np.array_equal(z['111'], np.asarray(
                          [original['crf32'][sid] for sid in ids], dtype=np.float32)),
                      'new receipt changed reused source scores '+tag)
                check(np.array_equal(z['000'] > cut,
                                     np.asarray([original['clean'][sid] for sid in ids]) > cut) and
                      np.array_equal(z['111'] > cut,
                                     np.asarray([original['crf32'][sid] for sid in ids]) > cut),
                      'reused endpoint decision changed '+tag)
            checks = {**endpoint['checks'], **endpoint['mixed_checks']}
            check(set(endpoint['checks']) == {'000','111'} and
                  set(endpoint['mixed_checks']) == {'100','010','101','011'},
                  'replay check keys '+tag)
            for key, record in checks.items():
                check(record['n'] == SPEC['n'] and record['flips'] == 0 and
                      record['max_abs'] < SPEC['max_abs_exclusive'],
                      ('replay check failed',tag,key))
    check(np.isfinite(values).all(), 'nonfinite A matrix')
    return values, thresholds, scales


def cell_effects(x):
    """Add the two fixed-trajectory gaps, interactions, and whole-event total."""
    check(x.shape[-1] == 8, 'event condition axis')
    by_key = {k:x[...,i] for i,k in enumerate(ORDER)}
    return np.stack((*[by_key[k] for k in ORDER],
                     by_key['100']-by_key['010'],
                     by_key['101']-by_key['011'],
                     by_key['110']-by_key['100']-by_key['010']+by_key['000'],
                     by_key['111']-by_key['101']-by_key['011']+by_key['001'],
                     by_key['111']-by_key['000']), axis=-1)


def pooled_counts(values, thresholds, labels):
    """Exact integer counts over the nine unseen sources, videos, and three seeds."""
    fake = np.asarray([g in HELD for g in labels], dtype=bool)
    check(fake.sum() == SPEC['held_n'], 'held count denominator')
    result = {}
    for ai,arm in enumerate(ARMS):
        hits = values[:, :, ai, :] > thresholds[None,:,ai,None]
        lost = hits[:,:,ORDER.index('000')] & ~hits[:,:,ORDER.index('111')]
        r_in = lost & ~hits[:,:,ORDER.index('100')]
        r_back = lost & hits[:,:,ORDER.index('011')]
        d_in = lost & ~hits[:,:,ORDER.index('010')]
        d_back = lost & hits[:,:,ORDER.index('101')]
        r_both, d_both = r_in & r_back, d_in & d_back
        subset = fake[:,None]
        r_both &= subset
        d_both &= subset
        lost &= subset
        r_in &= subset
        r_back &= subset
        d_in &= subset
        d_back &= subset
        result[arm] = {
            'lost': int(lost.sum()),
            'R_in': int(r_in.sum()),
            'R_back': int(r_back.sum()),
            'R_both': int(r_both.sum()),
            'D_in': int(d_in.sum()),
            'D_back': int(d_back.sum()),
            'D_both': int(d_both.sum()),
            'both': int((r_both & d_both).sum()),
            'neither': int((lost & ~r_both & ~d_both).sum()),
        }
    return result


def bootstrap(values, thresholds, scales, labels, ancestors):
    """Paired source/ancestor and seed resampling, independently rebuilt from integers."""
    groups = source_rows([
        {'sample_id':str(i), 'ancestor_id':ancestors[i],
         'generator':labels[i] if labels[i] not in (REAL,'pika','WildScrape') else
                     ('' if labels[i] == REAL else labels[i]),
         'real_source':REAL if labels[i] == REAL else '',
         'label':int(labels[i] != REAL)}
        for i in range(len(labels))
    ])
    ordered_names = (REAL, *HELD)
    check(set(ordered_names).issubset(groups), 'missing resampling groups')
    rng = np.random.default_rng(SPEC['rng'])
    # Draw each source's ancestor indices in the registered order, followed by seed indices.
    draws = {}
    for source in ordered_names:
        indices = np.asarray(groups[source], dtype=np.int64)
        check(len(indices) > 0, 'empty source '+source)
        draws[source] = rng.integers(len(indices), size=(DRAWS,len(indices)))
    seed_draws = rng.integers(len(SEEDS), size=(DRAWS,len(SEEDS)))

    margin = (values - thresholds[None,:, :,None]) / scales[None,:, :,None]
    hits = (values > thresholds[None,:, :,None]).astype(np.float64)
    # Per-group arrays include point at [0], then 4,000 paired resamples.
    by_source = {}
    for source in ordered_names:
        rows = np.asarray(groups[source], dtype=np.int64)
        hit_rows = hits[rows]
        margin_rows = margin[rows]
        group_hit = np.empty((DRAWS+1,len(ARMS),len(ORDER)), dtype=np.float64)
        group_margin = np.empty_like(group_hit)
        group_hit[0] = hit_rows.mean(axis=(0,1))
        group_margin[0] = margin_rows.mean(axis=(0,1))
        for b in range(DRAWS):
            take = draws[source][b]
            seed = seed_draws[b]
            group_hit[b+1] = hit_rows[take][:,seed].mean(axis=(0,1))
            group_margin[b+1] = margin_rows[take][:,seed].mean(axis=(0,1))
        by_source[source] = (group_hit, group_margin)

    held_hit = np.mean([by_source[g][0] for g in HELD], axis=0)
    held_margin = np.mean([by_source[g][1] for g in HELD], axis=0)
    real_hit, real_margin = by_source[REAL]
    raw_by_metric = {
        'recall': held_hit,
        'margin': held_margin,
        'fpr': real_hit,
        'real_margin': real_margin,
    }
    result = {}
    for metric, raw in raw_by_metric.items():
        # raw: draw x base-arm x 8 cells. Contrasts use the same draw across arms.
        expanded = cell_effects(raw)
        arm_values = {
            arm: expanded[:,i,:] for i,arm in enumerate(ARMS)
        }
        arm_values['SD-OD'] = expanded[:,ARMS.index('SD'),:] - expanded[:,ARMS.index('OD'),:]
        arm_values['SD-SF'] = expanded[:,ARMS.index('SD'),:] - expanded[:,ARMS.index('SF'),:]
        result[metric] = {}
        for arm, array in arm_values.items():
            result[metric][arm] = {}
            for j,key in enumerate(OUTPUT_KEYS):
                ci = np.percentile(array[1:,j], [2.5,97.5])
                result[metric][arm][key] = dict(point=float(array[0,j]),
                                                ci=[float(ci[0]),float(ci[1])])
    return result


def main():
    free(OUT)
    code, clean_idx, crf_idx, ids, ancestors, labels, panel, prior = panel_inputs()
    receipt_path = OUT/'a_receipt.json'
    baseline_path = OUT/'a_baseline.json'
    receipt = read(receipt_path)
    check(receipt['verified'] and not receipt['training'] and not receipt['refit'] and
          receipt['run'] == SPEC['run'] and receipt['commit'] == '7e9e99abbc63b8e1b8c1ff3c6d4cfa1a091946c7' and
          receipt['config'] == sha(RECORD/'run.json') and
          receipt['plan'] == sha(RECORD/'PLAN.md') and
          receipt['protocol'] == sha(RECORD/'a/PROTOCOL.md') and
          receipt['baseline'] == sha(baseline_path) and receipt['panel'] == panel and
          receipt['order'] == list(ORDER), 'A receipt contract')
    check(set(receipt['endpoints']) == {f'{s}-{a}' for s in SEEDS for a in ARMS},
          'A endpoint matrix')
    baseline = read(baseline_path)
    check(set(baseline) == set(receipt['endpoints']), 'A baseline matrix')
    for tag, endpoint in receipt['endpoints'].items():
        check(baseline[tag] == {k:endpoint[k] for k in ('model','checks','parent_sha256')},
              'A baseline mismatch '+tag)
    values, thresholds, scales = old_scores(clean_idx, crf_idx, ids, ancestors, prior, receipt)
    counts = pooled_counts(values, thresholds, labels)
    points = bootstrap(values, thresholds, scales, labels, ancestors)
    check(free(OUT) > 15 << 30, 'space floor')
    result = dict(
        verified=True, commit=code['commit'], archive=code['archive_sha256'],
        run=SPEC['run'], config=sha(RECORD/'run.json'), plan=sha(RECORD/'PLAN.md'),
        protocol=sha(RECORD/'a/PROTOCOL.md'), receipt=sha(receipt_path),
        parent_receipt=sha(PRIOR/'receipt.json'), panel=panel,
        seeds=list(SEEDS), arms=list(ARMS), order=list(ORDER), draws=DRAWS,
        rng=SPEC['rng'], metric_definitions={
            'recall':'nine-source macro fraction with logit strictly above the seed/arm calibration threshold',
            'margin':'nine-source macro mean (logit-threshold)/calibration population SD',
            'fpr':'Kinetics-400 fraction with logit strictly above the seed/arm calibration threshold',
            'real_margin':'Kinetics-400 mean (logit-threshold)/calibration population SD',
            'gap0':'100-010', 'gap1':'101-011',
            'interaction0':'110-100-010+000', 'interaction1':'111-101-011+001',
            'total':'111-000',
        },
        points={arm:{metric:points[metric][arm] for metric in METRIC_NAMES}
                for arm in (*ARMS,'SD-OD','SD-SF')},
        counts=counts)
    pin(OUT/'a_independent.json', result)
    print('verified A independent reconstruction', result['points']['SD']['recall']['gap0'],
          'counts', {a:counts[a]['lost'] for a in ARMS}, flush=True)


if __name__ == '__main__':
    import torch
    torch.set_num_threads(2)
    with lock_new(OUT/'a_independent.lock'):
        main()
