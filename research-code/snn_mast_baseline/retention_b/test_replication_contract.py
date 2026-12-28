"""Synthetic, in-memory receipts only. The mock seals confer no real authorization."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import unittest

from replication_contract import BLIND, INVENTORY, LIMIT, REVISION, inspect_one, run


def seal(name):
    return sha256(('synthetic-only:' + name).encode()).hexdigest()


def encode(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True).encode()


def synthetic(role='Wan2.1'):
    source = dict(dataset='AIGVDBench', revision=REVISION, split='train', unassigned=True,
                  ancestor_sha256=seal('ancestor'), content_cluster_sha256=seal('content'),
                  member_id_sha256=seal('member'), source_receipt_sha256=seal('provenance'),
                  file_sha256=seal('original'), role=role, label=int(role != 'real'))
    authorization = dict(scope='single-chain-metadata', purpose='preflight-only', inventory_sha256=INVENTORY,
                         approval_sha256=seal('approval'), membership_sha256=seal('membership'),
                         selected_member_sha256=seal('member'), selected_role=role)
    rights = dict(scope='single-chain-metadata', granted=True, member_id_sha256=seal('member'),
                  upstream_rights_sha256=seal('upstream rights'), output_rights_sha256=seal('output rights'))
    blind = dict(ledger_sha256=seal('ledger'), receipt_sha256=seal('blind'), ancestor_sha256=seal('ancestor'),
                 content_cluster_sha256=seal('content'), file_sha256=seal('original'),
                 history='clear', sealed='clear', cross_split='clear', exact_bytes='clear',
                 near_duplicate='clear', lineage_reuse='clear')
    if role == 'real':
        lineage = dict(mode='capture', capture_verified=True, mother_id_sha256=seal('mother'),
                       original_sha256=seal('original'), receipt_sha256=seal('capture'))
    else:
        lineage = dict(mode='T2V', generator=role, version_sha256=seal('version'),
                       submission_sha256=seal('submission'), task_id_sha256=seal('task'),
                       first_output_sha256=seal('original'), receipt_sha256=seal('job'))
    native = dict(stage='first-output', media_sha256=seal('original'), probe_sha256=seal('probe'),
                  encoding_history_sha256=seal('history'), width=832, height=480, sar='1/1', rotation=0,
                  constant_format=True, codec='h264', pixel_format='yuv420p', pts_source='frame.pts',
                  fps='16/1', time_base='1/1600', pts=list(range(-100, 1501, 100)), frame_count=17,
                  last_duration_ticks=100)
    return dict(schema='retention-b/native-1', authorization=authorization, source=source,
                rights=rights, blind=blind, lineage=lineage, native=native)


class SingleChainTests(unittest.TestCase):
    def outcome(self, payload, expected, reason=None):
        report = inspect_one(payload, sha256(payload).hexdigest())
        self.assertEqual(report['status'], expected, report)
        if reason is not None:
            self.assertEqual(report['reason'], reason)
        self.assertEqual(report['admitted_sources'], 0)
        for flag in ('training_allowed', 'calibration_allowed', 'panel_access', 'media_access', 'platform_access'):
            self.assertIs(report[flag], False)

    def reject_changes(self, changes, role='Wan2.1'):
        for section, key, value in changes:
            with self.subTest(section=section, key=key, value=value):
                record = synthetic(role)
                record[section][key] = value
                self.outcome(encode(record), 'STOP')

    def test_one_role_only_never_releases_work(self):
        for role in ('real', 'HunyuanVideo', 'Wan2.1'):
            record = synthetic(role)
            self.outcome(encode(record), 'METADATA_OK_STOP')
            self.outcome(encode([record]), 'STOP')
            self.outcome(encode([record, record]), 'STOP')
            self.outcome(encode(record) + b'\n' + encode(record), 'STOP')
            self.outcome(encode(dict(record, scores=[])), 'STOP', 'receipt.extra')

    def test_no_external_pin_does_not_consume_stdin(self):
        payload = encode(synthetic())
        for arguments in ([], ['--controller-sha256', '0'*64], ['--other', seal('fake')],
                          ['--controller-sha256', seal('fake'), '--train']):
            stream = BytesIO(payload)
            self.assertEqual(run(arguments, stream)['reason'], 'controller.seal')
            self.assertEqual(stream.tell(), 0)
        self.assertEqual(inspect_one(payload)['reason'], 'controller.seal')
        pin = sha256(payload).hexdigest()
        self.assertEqual(inspect_one(payload + b'\n', pin)['reason'], 'controller.mismatch')
        self.assertEqual(run(['--controller-sha256', pin], BytesIO(payload))['status'], 'METADATA_OK_STOP')
        stream.close()
        self.assertEqual(run(['--controller-sha256', pin], stream)['reason'], 'payload.unreadable')

    def test_reject_ambiguous_or_unbounded_input(self):
        for payload in (b'', b'\xff', b'{}', b'null', b' ' * (LIMIT+1)):
            self.outcome(payload, 'STOP')
        valid = encode(synthetic())
        self.outcome(valid.replace(b'"label":1', b'"label":0,"label":1'), 'STOP', 'json.duplicate')
        for value in (b'NaN', b'Infinity', b'832.0', b'1e80'):
            self.outcome(valid.replace(b'"width":832', b'"width":' + value), 'STOP', 'json.non_integer')
        for value in (b'-9223372036854775808', b'9223372036854775808', b'1'*100):
            self.outcome(valid.replace(b'-100,0,', value + b',0,'), 'STOP', 'json.integer_range')
        stream = BytesIO(b' ' * (LIMIT+100))
        self.assertEqual(run(['--controller-sha256', seal('pin')], stream)['reason'], 'payload.size')
        self.assertEqual(stream.tell(), LIMIT+1)

    def test_every_field_required_and_digests_not_placeholders(self):
        for role in ('Wan2.1', 'real'):
            original = synthetic(role)
            for section, values in original.items():
                missing = deepcopy(original)
                del missing[section]
                self.outcome(encode(missing), 'STOP', 'receipt.' + section)
                if not isinstance(values, dict):
                    continue
                for key in values:
                    with self.subTest(role=role, section=section, key=key):
                        missing = deepcopy(original)
                        del missing[section][key]
                        self.outcome(encode(missing), 'STOP', section + '.' + key)
                        if key.endswith('_sha256'):
                            missing[section][key] = 'a' * 64
                            self.outcome(encode(missing), 'STOP', section + '.' + key)

    def test_unknown_or_wrong_field_types_do_not_pass(self):
        for role in ('Wan2.1', 'HunyuanVideo', 'real'):
            original = synthetic(role)
            for section, values in original.items():
                if isinstance(values, dict):
                    for key in values:
                        for invalid in (None, '', [], {}, {'unknown':None}, ['first', 'second']):
                            with self.subTest(role=role, section=section, key=key, invalid=invalid):
                                record = deepcopy(original)
                                record[section][key] = invalid
                                self.outcome(encode(record), 'STOP')

    def test_deny_old_material_scope_or_role_substitution(self):
        self.reject_changes([('source', 'split', split) for split in
                             ('test', '399', '400', '989', '993', '187', 'development', 'final', None)])
        self.reject_changes([('source', 'dataset', 'external'), ('source', 'revision', seal('old')[:40]),
                             ('source', 'unassigned', False), ('source', 'unassigned', 1),
                             ('source', 'role', 'Wan2.2'), ('source', 'label', 0), ('source', 'label', True),
                             ('source', 'path', 'not-an-input'), ('authorization', 'selected_role', 'real'),
                             ('authorization', 'purpose', 'calibration'), ('authorization', 'scope', 'training'),
                             ('authorization', 'inventory_sha256', seal('other-list')),
                             ('authorization', 'selected_member_sha256', seal('another-member'))])

    def test_permissions_and_blinded_exclusions_fail_closed(self):
        self.reject_changes([('rights', 'granted', False), ('rights', 'granted', 1),
                             ('rights', 'scope', 'public'), ('rights', 'member_id_sha256', seal('other'))])
        self.reject_changes([('blind', key, value) for key in BLIND for value in ('hit', 'unknown', True, None)])
        self.reject_changes([('blind', key, seal('unbound')) for key in
                             ('ancestor_sha256', 'content_cluster_sha256', 'file_sha256')])

    def test_first_output_is_not_a_reference_or_reencode(self):
        self.reject_changes([('lineage', 'mode', 'I2V'), ('lineage', 'generator', 'HunyuanVideo'),
                             ('lineage', 'task_id_sha256', seal('submission')),
                             ('lineage', 'first_output_sha256', seal('other')),
                             ('lineage', 'mother_id_sha256', seal('filename')),
                             ('native', 'stage', 'archive'), ('native', 'media_sha256', seal('derivative'))])
        self.reject_changes([('lineage', 'mode', 'T2V'), ('lineage', 'capture_verified', False),
                             ('lineage', 'original_sha256', seal('derivative'))], role='real')

    def test_rational_and_variable_timestamps_are_not_regenerated(self):
        record = synthetic()
        record['native']['pts'][1] += 10
        self.outcome(encode(record), 'METADATA_OK_STOP')
        record['native'].update(fps='30000/1001', time_base='1/30000', pts=[1001*index for index in range(31)],
                                frame_count=31, last_duration_ticks=1001)
        self.outcome(encode(record), 'METADATA_OK_STOP')
        record['native']['fps'] = '30/1'
        self.outcome(encode(record), 'STOP', 'native.rate')

    def test_missing_native_timing_and_encoding(self):
        self.reject_changes([('native', key, value) for key in ('fps', 'time_base', 'sar')
                             for value in (0, '-1/2', '1/0', '0/1', 'N/A', '29.97')])
        self.reject_changes([('native', 'pts_source', 'estimated'), ('native', 'width', True),
                             ('native', 'height', 0), ('native', 'constant_format', False),
                             ('native', 'rotation', 1), ('native', 'codec', 'unknown'),
                             ('native', 'pixel_format', 'n/a'), ('native', 'frame_count', 16),
                             ('native', 'last_duration_ticks', 0), ('native', 'time_base', '1/1599')])

    def test_pts_order_span_and_eight_distinct_ordinals(self):
        for invalid in (None, False, -100, -200, 100):
            record = synthetic()
            record['native']['pts'][1] = invalid
            self.outcome(encode(record), 'STOP', 'native.pts')
        record = synthetic()
        record['native']['pts'].pop()
        record['native']['frame_count'] -= 1
        self.outcome(encode(record), 'STOP', 'native.span')
        record = synthetic()
        record['native']['pts'][1:3] = [150, 175]
        self.outcome(encode(record), 'STOP', 'native.window')


if __name__ == '__main__':
    unittest.main()
