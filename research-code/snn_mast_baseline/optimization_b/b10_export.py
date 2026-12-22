"""Compact aggregate exports. Never include row IDs, logits by clip or training indices."""

import csv
import io

from b10_stats import ROLES, SEEDS


def csv_data(records):
    fields = list(dict.fromkeys(key for item in records for key in item))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()


def reports(panels, training):
    endpoints, comparisons, modes, repeats, transfers = [], [], [], [], []
    for panel, table in panels.items():
        for name, cell in sorted(table['cells'].items()):
            seed, source, arm, method = name.split('-')
            item = dict(panel=panel, seed=seed, source=source, arm=arm, method=method)
            for index, rank in enumerate((21, 5)):
                item[f'threshold_rank{rank}'] = cell['thresholds'][index]
                for role, count in zip(ROLES, cell['counts'][index]):
                    item[f'{role}_rank{rank}'] = count
            for field, value in cell['points'].items():
                if 'recalibrated' not in field:
                    item[field] = value
            for label, value in zip(('p05', 'p50', 'p95'), cell['real_margin_q05_q50_q95']):
                item['margin_' + label] = value
            endpoints.append(item)
        for key, metrics in sorted(table['paired'].items()):
            pair, arm, source = key.split('/')
            for label, values in metrics.items():
                item = dict(panel=panel, contrast=pair, arm=arm, source=source, metric=label, mean=values['mean'],
                            ci_low=values['ci95'][0], ci_high=values['ci95'][1])
                for column in ('seeds', 'omit'):
                    item.update({f'{column}_{seed}':score for seed, score in zip(SEEDS, values[column])})
                comparisons.append(item)
        for key, table_row in sorted(table['switches'].items()):
            source, arm, target, role = key.split('/')
            group = dict(panel=panel, source=source, arm=arm, target=target, role=role)
            columns = [f'bits_{code:03b}' for code in range(8)]
            for seed, values in zip(SEEDS, table_row['modes']):
                modes.append(dict(**group, unit=str(seed), **dict(zip(columns, values))))
            modes.append(dict(**group, unit='events', **dict(zip(columns, map(sum, zip(*table_row['modes']))))))
            modes.append(dict(**group, unit='any_seed', **dict(zip(columns, table_row['same_seed_unique']))))
            for event, matrix in table_row['joint'].items():
                repeats.append(dict(**group, event=event, **{f'hard{hard}_random{random}':value
                    for hard, row in enumerate(matrix) for random, value in enumerate(row)}))
            for pair, data in table_row['pairs'].items():
                row = dict(**group, contrast=pair, add=sum(data['add']), remove=sum(data['remove']), net=data['net'])
                for event in ('add', 'remove'):
                    row.update({f'{event}_{seed}':num for seed, num in zip(SEEDS, data[event])})
                    row.update({f'{event}_repeat_{times}':num for times, num in enumerate(data[event + '_repeat'])})
                transfers.append(row)
    selections = [dict(endpoint=name, **values) for name, values in sorted(training['selections'].items())]
    return {f'B10_{name}.csv':csv_data(rows) for name, rows in [
        ('ENDPOINTS', endpoints), ('PAIRED', comparisons), ('MODES', modes), ('REPEATS', repeats),
        ('TRANSFERS', transfers), ('SELECTION', selections), ('OVERLAP', training['overlaps'])]}
