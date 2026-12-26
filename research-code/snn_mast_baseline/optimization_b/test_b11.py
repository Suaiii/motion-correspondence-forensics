"""Synthetic acceptance only: no old models, panel data, optimizer or parameter updates."""

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''

from collections import Counter
from copy import deepcopy
from itertools import combinations, product
import json
import random
import unittest

import numpy as np
import torch

import b9_loss
import b11_admit as admit
import b11_loss as loss
from b10_selection import schedule
from b11_control import audit, canonical, construct, matched_positions
from b11_flow import assign, change_identity
from b11_inputs import batches_for, open_training
from b11_replay import replay
from b11_verify import analytical, check, check_assignment, check_flow, compare, verify_replay


def gradient_acceptance():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(20261223)
    maxima = Counter()
    cases = 0
    for size, real_count in ((64, 32), (45, 22), (45, 23)):
        labels = torch.ones(size, dtype=torch.float64)
        labels[torch.randperm(size)[:real_count]] = 0
        real = (labels == 0).nonzero().flatten()
        for positive in (True, False):
            values = torch.linspace(-3., .9, size, dtype=torch.float64)
            values[real[:2]] = 2.
            values[real[2]] = 0.
            if not positive:
                values[real] = -values[real].abs()
            for method, guard in product(('D', 'hard', 'random', 'M'), (False, True)):
                positions = {'M': real[[0, 1]], 'random': b9_loss.random_positions(labels, 101, 'H', 1)}.get(method)
                probe = values.clone().requires_grad_(True)
                terms = loss.effective(probe, labels, method, positions, guard=guard)
                expected, = torch.autograd.grad(terms.total, probe, retain_graph=True)
                reference = analytical(values.numpy(), labels.numpy(), method,
                                       None if positions is None else positions.tolist(), guard)
                errors = compare(terms, expected, reference)
                maxima['loss'] = max(maxima['loss'], errors[0])
                maxima['gradient'] = max(maxima['gradient'], errors[1])
                if guard:
                    derivative, = torch.autograd.grad(terms.guard, probe)
                    check((derivative[labels == 1] == 0).all() and (positive or not derivative.any()), 'Guard leakage')
                    np.testing.assert_allclose(derivative.numpy(), reference[2][2], atol=1e-10, rtol=0)
                if method == 'hard' and positive:
                    check(torch.equal(terms.positions, real[:2]), 'Unstable hard ties')
                clips = values.clone().requires_grad_(True)
                replay = loss.backward(torch.nn.Identity(), lambda batch: batch, clips, labels, method, positions,
                                       guard=guard)
                check(torch.equal(replay.total, terms.total) and torch.equal(replay.positions, terms.positions),
                      'Effective/micro loss or slots')
                maxima['micro'] = max(maxima['micro'], float((expected - clips.grad).abs().max()))
                if not guard:
                    old = values.clone().requires_grad_(True)
                    if method == 'D':
                        original = torch.nn.functional.binary_cross_entropy_with_logits(old, labels)
                        original.backward()
                    else:
                        bce, ranking, selected = b9_loss.backward(torch.nn.Identity(), lambda batch: batch, old,
                            labels, 'hard' if method == 'hard' else 'random', positions)
                        check(torch.equal(selected, replay.positions), 'B9 slot mismatch')
                        original = bce + .25 * ranking
                    maxima['disabled'] = max(maxima['disabled'], abs(float(original.detach() - replay.total)),
                                             float((expected - old.grad).abs().max()))
                cases += 1
    check(max(maxima.values()) <= 1e-10, 'FP64 acceptance')
    return dict(cases=cases, maximum=dict(maxima))


class LossChecks(unittest.TestCase):
    def test_gradients_full_micro_legacy(self):
        report = gradient_acceptance()
        self.assertEqual(report['cases'], 48)
        print('FP64', json.dumps(report, sort_keys=True))

    def test_replay_rng_bn_and_chain_rule(self):
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(29)
        for size, actual in ((64, 32), (45, 22), (45, 23)):
            labels = torch.tensor([0] * actual + [1] * (size - actual), dtype=torch.float64)
            clips = torch.randn(size, 4, dtype=torch.float64)
            clips[1] = clips[0]
            for method in ('hard', 'M', 'random', 'D'):
                direct = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(.2),
                                             torch.nn.Linear(4, 1), torch.nn.Flatten(0)).double().train()
                replay = deepcopy(direct)
                slots = torch.tensor([0, 1]) if method in ('M', 'random') else None
                state = torch.get_rng_state()
                joined = torch.cat([direct(chunk) for chunk in clips.split(8)])
                terms = loss.effective(joined, labels, method, slots)
                terms.total.backward()
                after = torch.get_rng_state()
                torch.set_rng_state(state)
                result = loss.backward(replay, replay, clips, labels, method, slots)
                self.assertTrue(torch.equal(after, torch.get_rng_state()))
                self.assertTrue(torch.equal(result.positions, terms.positions))
                self.assertAlmostEqual(float(result.total), float(terms.total.detach()), places=12)
                for baseline, seen in zip(direct.buffers(), replay.buffers()):
                    self.assertTrue(torch.equal(seen, baseline))
                for baseline, seen in zip(direct.parameters(), replay.parameters()):
                    self.assertTrue(torch.equal(baseline, seen))
                    torch.testing.assert_close(baseline.grad, seen.grad, atol=1e-10, rtol=0)

    def test_bad_slots_roles_and_labels(self):
        labels = torch.tensor([0] * 22 + [1] * 23)
        logits = torch.zeros(45)
        for slots in ([0, 0], [0, 22], [-1, 0], [1, 45], [4], [1., 2.], [[0, 1]]):
            with self.assertRaises(ValueError):
                loss.effective(logits, labels, 'M', torch.tensor(slots))
        for bad in (torch.zeros(45), torch.ones(45), labels + 1, labels - 1, labels[:44], labels[:, None]):
            with self.assertRaises(ValueError):
                loss.effective(logits, bad, 'hard')
        for method, slots in [('hard', torch.tensor([2, 3])), ('D', torch.tensor([2, 3])),
                              ('M', None), ('random', None), ('typo', None)]:
            with self.assertRaises(ValueError):
                loss.effective(logits, labels, method, slots)
        with self.assertRaises(ValueError):
            loss.effective(logits + float('nan'), labels, 'hard')

    def test_guard_includes_unselected_and_replay_rejects_drift(self):
        values = torch.ones(45, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([0] * 22 + [1] * 23)
        result = loss.effective(values, labels, 'hard')
        penalty, = torch.autograd.grad(result.guard, values)
        self.assertEqual(result.positions.tolist(), [0, 1])
        self.assertEqual(int((penalty > 0).sum()), 22)
        base, rank, positions = loss.b9_backward(torch.nn.Identity(), lambda batch: batch, values, labels, 'hard',
                                                guard=True)
        self.assertEqual(positions.tolist(), [0, 1])
        self.assertAlmostEqual(float(base + .25 * rank), float(result.total.detach()), places=12)
        with self.assertRaises(ValueError):
            loss.b9_backward(torch.nn.Identity(), lambda batch: batch, values, labels, 'hard', weight=.5)
        with self.assertRaises(ValueError):
            loss.backward(torch.nn.Identity(), lambda batch: batch + int(torch.is_grad_enabled()), values, labels, 'D')


class AssignmentChecks(unittest.TestCase):
    def test_duplicate_slots_and_cut(self):
        for batches, target, expected in [([[7, 7, 9]], {7: 2}, 2), ([[]], {7: 2}, 0),
                                          ([[7], [7, 8, 8]], {7: 2, 8: 2}, 3),
                                          ([[7, 7, 7], [8, 8]], {7: 3, 8: 1}, 3)]:
            result = assign(batches, target)
            self.assertEqual(check_flow(batches, target, result), expected)
            self.assertEqual(result, assign(batches, target))
        result['cut']['steps'] = []
        with self.assertRaises(ValueError):
            check_flow(batches, target, result)

    def test_slot_tampering(self):
        batches = [[2, 3, 1, 4]]
        target = {1: 1, 2: 1, 3: 0}
        for slots in ([0, 0], [0, 1], [0, 3], [0, 4], [0, -1], [2]):
            changed = assign(batches, target)
            changed['slots'][0] = slots
            with self.assertRaises(ValueError):
                check_flow(batches, target, changed)

    def test_exhaustive_small_flows(self):
        rng = random.Random(29)
        for case in range(60):
            batches = [[rng.randrange(4) for slot in range(rng.randrange(5))] for step in range(3)]
            target = {0: 0, 1: 0, 2: 0}
            for visit in range(6):
                target[rng.randrange(3)] += 1
            choices = [[group for width in range(3) for group in combinations([row for row in batch if row in target], width)]
                       for batch in batches]
            legal = [sum(map(len, plan)) for plan in product(*choices)
                     if not Counter(row for pair in plan for row in pair) - Counter(target)]
            self.assertEqual(check_flow(batches, target, assign(batches, target)), max(legal))

    def test_identity_strata_and_positive_control(self):
        batches = [[1, 2, 3, 4] for step in range(48)] + [[3, 4]]
        exposure = {1: 48, 2: 48, 3: 49, 4: 49}
        counts = {1: 16, 2: 30, 3: 28, 4: 24}
        receivers, target = change_identity(exposure, counts, 101, 'W')
        plan = dict(receivers=list(map(receivers.get, sorted(exposure))), target=list(map(target.get, sorted(exposure))),
                    positive=assign(batches, counts), matched=assign(batches, target))
        self.assertEqual(check_assignment(101, 'W', batches, exposure, counts, plan)[1], 98)
        plan['receivers'].reverse()
        with self.assertRaises(ValueError):
            check_assignment(101, 'W', batches, exposure, counts, plan)
        with self.assertRaises(ValueError):
            change_identity(exposure, dict(counts, invalid=0), 101, 'H')


def synthetic_materials():
    manifest = {}
    for split, size in admit.SIZES.items():
        groups = []
        for number in range(size):
            key = f'{split}-{number}'
            group = dict(ancestor=key, mother='mother-' + key, origin='synthetic', real_capture_verified=True,
                         source_sha256=admit.digest(['source', key]), roles={})
            for role in (['real'] if split == 'calibration' else admit.ROLES):
                name = key + role
                record = dict(role=role, label=admit.ROLES[role], mother=group['mother'], ancestor=key,
                              source_sha256=group['source_sha256'], licensed=True, rights_sha256=admit.digest('rights'),
                              chain_verified=True, chain_sha256=admit.digest(['chain', name]),
                              processing_sha256=admit.digest('symmetric'), media=admit.digest(['media', name]),
                              content=admit.digest(['content', name]), native=dict(verified=True, width=960, height=544,
                              fps='24', pts=list(range(8)), time_base='1/24', codec='h264', pixel_format='yuv420p',
                              probe_sha256=admit.digest(['probe', name])))
                if role != 'real':
                    record.update(mode='T2V', task_id=name, submission_sha256=admit.digest(['prompt', name]),
                                  first_output_sha256=admit.digest(['first', name]))
                group['roles'][role] = record
            groups.append(group)
        manifest[split] = dict(id='fresh-' + split, purpose=split, unexposed=True, groups=groups)
    return manifest


class RehearsalChecks(unittest.TestCase):
    def test_preseal_read_refused(self):
        with self.assertRaises(ValueError):
            open_training({}, {}, {}, {'plans': {}, 'phase': 'incomplete'})

    def test_whole_schedule(self):
        torch.set_num_threads(1)
        cfg = dict(tail_period=19, steps=612, schedule_salt='synthetic', original_lr_period=323, original_updates=918)
        recipe = dict(epochs=3, lr=.0001)
        rows = {row: dict(ancestor_id=f'synthetic-{row//3}', label=int(row % 3 != 0), split='train',
                          archive_role=('real', 'HunyuanVideo', 'Wan2.1')[row % 3]) for row in range(1197)}
        seed, source, arm = 101, 'W', 'i1d1'
        original = schedule(rows, cfg, recipe, seed, source)
        ledger = {key: original[key] for key in ('order', 'lr', 'random_table_sha256')}
        ids = sorted(original['real'])
        src = dict(rows=rows, cfg=cfg, ids=ids, recipe=recipe, old={'audit': {'schedules': {'101-W': ledger}}})
        data = batches_for(src, seed, source)
        counts = {'hard': Counter(dict.fromkeys(ids, 0)), 'random': data['selected']}
        for batch in data['batches']:
            counts['hard'].update(sorted(row for row in batch if not row % 3)[:2])
        hashes = dict(hard='synthetic', random='synthetic')
        plan = json.loads(canonical(construct(seed, source, arm, data, counts, hashes)))
        record = audit(seed, source, arm, data, counts, hashes, plan)
        self.assertEqual(record['hard_witness_flow'], 1224)
        self.assertEqual(record['flow'] + record['deficit'], 1224)
        with self.assertRaises(ValueError):
            matched_positions(plan, 2, data['batches'][0])
        scores = {row: float(np.sin(.09223 * row)) for row in rows}
        result = json.loads(canonical(replay(ids, scores, data, plan)))
        self.assertEqual(result['checks']['batches'], 612 * (2 + int(record['feasible'])))
        independent = verify_replay(ids, scores, data, plan, result)
        self.assertLessEqual(independent['max_absolute_error'], 1e-10)
        result['replay']['random']['G_mass_on_rank_slots'] = 2.
        with self.assertRaises(ValueError):
            verify_replay(ids, scores, data, plan, result)


class EligibilityChecks(unittest.TestCase):
    def test_no_authority(self):
        self.assertFalse(admit.inspect_manifest(object())['metadata_valid'])
        self.assertFalse(admit.inspect_manifest({}, {'authorized': True, 'scope': 'training'})['metadata_valid'])

    def test_synthetic_only(self):
        manifest = synthetic_materials()
        excluded = {field: [admit.digest(field)] for field in admit.EXCLUSIONS}
        ticket = dict(authorized=True, scope='metadata-only', blind_clear=True, blind_receipt_sha256=admit.digest(17),
                      manifest_sha256=admit.digest(manifest), exclusions_sha256=admit.digest(excluded))
        result = admit.inspect_manifest(manifest, ticket, excluded)
        self.assertTrue(result['metadata_valid'], result)
        self.assertFalse(result['training_allowed'] or result['panel_access'])
        panel = manifest['primary']
        group = panel['groups'][0]
        other = manifest['calibration']['groups'][0]
        fake = group['roles']['Wan2.1']
        cases = [(panel, 'id', 'fresh-dev989'), (panel, 'id', 'fresh-993'), (panel, 'id', 'fresh-187'),
                 (group, 'mother', other['mother']), (group, 'ancestor', other['ancestor']),
                 (fake, 'content', other['roles']['real']['content']), (fake, 'media', excluded['media'][0]),
                 (fake, 'mode', 'I2V'), (fake, 'licensed', False), (fake, 'processing_sha256', admit.digest('other')),
                 (fake['native'], 'height', 720), (fake['native'], 'pts', [0] * 8), (fake, 'task_id', None),
                 (group['roles'], 'Wan2.1', None), (ticket, 'blind_clear', False), (panel, 'unexposed', False)]
        for record, key, value in cases:
            original = record.pop(key)
            if value is not None:
                record[key] = value
            ticket['manifest_sha256'] = admit.digest(manifest)
            result = admit.inspect_manifest(manifest, ticket, excluded)
            self.assertFalse(result['metadata_valid'], key)
            record[key] = original
        ticket['manifest_sha256'] = admit.digest('altered')
        self.assertFalse(admit.inspect_manifest(manifest, ticket, excluded)['metadata_valid'])
        print('Admission: synthetic metadata only; valid=1, rejected=', len(cases) + 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
