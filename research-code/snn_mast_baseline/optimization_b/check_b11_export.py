"""Check the pinned CPU receipts and training aggregates without opening any score archive."""

import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


RECORDS = Path(__file__).resolve().parents[3] / 'research/records/2026-12-04-snn-propagation/optimization-b'
RUN_SHA = '8f4f9c8d486093ae05eb57bf51b502fce12178b560ee7e3b24f9537a993851b4'
SEEDS = ('101', '103', '107')
ARMS = ('i1d1', 'i1d0')
CELLS = ['-'.join(key) for key in product(SEEDS, 'HW', ARMS)]
HISTORY = ('hard_B9', 'M_target', 'random_B9')
STATIC = ('hard@D', 'M', 'random')


def require(condition, label):
    if not condition:
        raise ValueError(label)


def checked(name, expected):
    data = (RECORDS / name).read_bytes()
    require(sha256(data).hexdigest() == expected, name)
    return data.decode()


def inputs():
    lines = checked('B11_RUN_20261223.sha256', RUN_SHA).splitlines()
    seals = {name: digest for digest, name in (line.split() for line in lines)}
    record = json.loads(checked('B11_RECEIPT.json', seals['B11_RECEIPT.json']))
    for phase in ('seal', 'replay', 'verify'):
        require(seals[phase + '.rc'] == sha256(b'0\n').hexdigest(), phase)
    for key, filename in [('snapshot', 'snapshot.zip'), ('manifest', 'src/manifest.json'),
                          ('training_contract', 'src/training_contract.json'), ('assignment', 'assignments.seal'),
                          ('config', 'src/B11_CONFIG.json'), ('draft', 'src/B11_STAGE2B_DRAFT.json'),
                          ('round', 'src/ROUND.json')]:
        require(record[key + '_sha256'] == seals[filename], key)
    cfg = json.loads(checked('B11_CONFIG.json', record['config_sha256']))
    draft = json.loads(checked('B11_STAGE2B_DRAFT.json', record['draft_sha256']))
    require(record['release'] == cfg['release'] == draft['release'] and record['base'] == cfg['base'] and
            record['run'] == cfg['run'] + '/' + record['commit'] and record['branch'] == cfg['branch'] and
            record['round_sha256'] == cfg['release_sha256']['ROUND.json'], 'Run identity')
    outcome = record['outcome']
    blocked = ('exit_code', 'gpu', 'parameter_updates', 'training', 'development_predictions', 'independent_opened')
    gate = outcome['material_gate']
    require(not any(record[key] for key in blocked) and not any([outcome['launch'], outcome['independent_materials'],
            draft['training_allowed'], draft['independent_panel_allowed'], gate['metadata_valid'],
            gate['panel_access'], gate['training_allowed']]), 'Run scope or admission')
    require(outcome['software_pass'] and outcome['feasible_M'] == len(CELLS) and
            not outcome['inactive_G'] and not outcome['infeasible'], 'Outcome')
    require(set(record['plan_sha256']) == set(record['replay_sha256']) == set(CELLS) and
            record['checks'] == dict(batches=612*36, logit_gradients=38560*36, component_gradients=38560*36*3,
                                     losses=612*36*4, exact=22608, statistics=1080), 'Coverage')
    tests = record['synthetic']
    require(tests['tests'] == 12 and tests['failures'] == 0 and tests['fp64']['cases'] == 48 and
            max(*record['maximum_errors'].values(), *tests['fp64']['maximum'].values()) <= 1e-10, 'FP64')
    refs = record['inputs']
    prior = json.loads(checked('B10_RECEIPT.json', refs['b10']))
    require(refs['real_ids'] == prior['audit']['train_real_sha256'] ==
            draft['freeze_before_opening']['real_ids_le_i64_sha256'], 'Training identity')
    require(refs['b9'] == prior['inputs']['b9_receipt'] and refs['b6_inputs'] == prior['inputs']['b6_inputs'] and
            refs['b4_receipt'] == prior['inputs']['b4_receipt'] and refs['schedules'] == prior['audit']['schedules'] and
            refs['b6_train'] == prior['audit']['O_train_npz'] and
            all(prior['cloud_sha256'][name] == digest for name, digest in refs['b10_training'].items()), 'B10 chain')
    tables = {}
    for filename, digest in record['export_sha256'].items():
        require(seals[filename] == digest, filename)
        tables[filename] = list(csv.DictReader(checked(filename, digest).splitlines()))
    old_name = 'B10_SELECTION.csv'
    prior_rows = csv.DictReader(checked(old_name, prior['export_sha256'][old_name]).splitlines())
    return tables, {row['endpoint']: row for row in prior_rows}


def keyed(rows, methods):
    result = {(row['endpoint'], row['method']): {field: float(value) for field, value in row.items()
              if field not in ('endpoint', 'method')} for row in rows}
    require(len(rows) == len(result) and set(result) == set(product(CELLS, methods)), 'Table keys')
    require(all(math.isfinite(value) for row in result.values() for value in row.values()), 'Non-finite value')
    return result


def equal(left, right, label):
    require(abs(left - float(right)) <= 1e-12, (label, left, right))


def check_cell(name, flow, history, replay, prior):
    hard, matched, random = [history[name, method] for method in HISTORY]
    require(flow['feasible'] == 'True' and flow['flow'] == flow['hard_witness_flow'] == '1224' and
            flow['deficit'] == flow['unfilled_steps'] == '0', name)
    for field in ('unique', 'zero', 'maximum', 'median', 'top1', 'count_top10', 'count_hhi', 'rate_top10', 'rate_hhi'):
        equal(hard[field], matched[field], (name, field))
    for field, key in [('unique', 'unique'), ('count_top10', 'top10'), ('count_hhi', 'hhi')]:
        equal(matched[field], flow[key], (name, field))
    aliases = dict(maximum='max_selected', top1='top1_fraction', count_top10='top10_fraction', count_hhi='hhi',
                   O_mean='logit_all', O_selected='logit_selected', O_rate_weighted='logit_adjusted',
                   rho_rate_O='rate_O_spearman')
    for method, row in [('hard', hard), ('random', random)]:
        previous = prior[name + '-' + method]
        for field in ('unique', 'selected', 'zero', 'median', 'rate_hhi', *aliases):
            equal(row[field], previous[aliases.get(field, field)], (name, method, field))
    for method, row in [('M', matched), ('random', random)]:
        for field, value in row.items():
            equal(value, replay[name, method][field], (name, method, field))
    anchor = replay[name, 'hard@D']
    for row in (hard, matched, random, *(replay[name, method] for method in STATIC)):
        require(row['selected'] == 1224 and row['unique'] + row['zero'] == 399 and
                row['G_unique'] == anchor['G_unique'] and row['O_mean'] == anchor['O_mean'], name)
        equal(row['top1'], row['maximum']/1224, name)
        equal(row['top40_coverage'], row['top40_unique']/40, name)
        equal(row['G_share_selected'], row['G_selected_slots']/1224, name)
        equal(row['G_slot_coverage'], row['G_selected_slots']/anchor['G_active_slots'], name)
        equal(row['G_unique_coverage'], row['G_unique_selected']/anchor['G_unique'], name)
    for method in STATIC:
        row = replay[name, method]
        for field in ('BCE_real_l1', 'BCE_mean', 'G_mean', 'G_real_l1', 'G_active_slots', 'G_active_steps',
                      'G_grad_top10', 'G_grad_hhi'):
            equal(row[field], anchor[field], (name, method, field))
        bce, rank, guard = (row[key + '_real_l1'] for key in ('BCE', 'rank', 'G'))
        equal(row['G_slot_rate'], row['G_active_slots']/19280, name)
        equal(row['G_over_BCE'], guard/bce, name)
        equal(row['weighted_G_over_BCE'], .25*guard/bce, name)
        equal(row['weighted_rank_over_BCE'], .25*rank/bce, name)
        equal(row['G_part_real'], guard/(4*bce + rank + guard), name)
        equal(row['total_mean'], row['BCE_mean'] + .25*(row['rank_mean'] + row['G_mean']), name)
        require(row['gaps'] == 1224 - row['unique'] and 0 <= row['same_step'] <= row['gaps'] and
                0 <= row['G_mass_on_rank_slots'] <= row['G_mass_on_rank_rows'] <= 1 + 1e-12, name)


def summarize(table, methods, fields):
    print('arm source method', *fields)
    for arm, source, method in product(ARMS, ('H', 'W', 'HW'), methods):
        group = [table[f'{seed}-{direction}-{arm}', method] for seed, direction in product(SEEDS, source)]
        print(arm, source, method, *(f'{mean(row[key] for row in group):.6f}' for key in fields))


def main():
    tables, prior = inputs()
    flows = {row['endpoint']: row for row in tables['B11_FLOW.csv']}
    require(len(tables['B11_FLOW.csv']) == len(flows) == 12 and set(flows) == set(CELLS), 'Flow keys')
    history = keyed(tables['B11_COUNTS.csv'], HISTORY)
    replay = keyed(tables['B11_REPLAY.csv'], STATIC)
    for seed, source in product(SEEDS, 'HW'):
        first, second = [flows[f'{seed}-{source}-{arm}'] for arm in ARMS]
        for field in ('mapping_sha256', 'fixed48', 'fixed49', 'random_sha256'):
            require(first[field] == second[field], (seed, source, field))
    for name, flow in flows.items():
        check_cell(name, flow, history, replay, prior)
    print('OK: 19 seals indexed, 12 flows, 24 prior training records, 36 count rows, 36 replay rows')
    summarize(history, HISTORY, ('unique', 'count_top10', 'count_hhi', 'O_selected', 'rho_rate_O',
                                 'top40_coverage', 'top40_mass', 'G_share_selected'))
    coverage = ('G_slot_rate', 'G_over_BCE', 'weighted_G_over_BCE', 'G_grad_top10', 'G_mass_on_rank_slots')
    print('hard@D: endpoint G_unique G_active_slots G_active_steps', *coverage)
    for name in CELLS:
        row = replay[name, 'hard@D']
        print(name, *(int(row[key]) for key in ('G_unique', 'G_active_slots', 'G_active_steps')),
              *(f'{row[key]:.6f}' for key in coverage))
    summarize(replay, STATIC, (*coverage, 'G_share_selected', 'rank_mass_on_G', 'G_mass_on_rank_rows',
                               'G_part_real', 'weighted_rank_over_BCE', 'rank_grad_top10', 'within19_fraction'))


if __name__ == '__main__':
    main()
