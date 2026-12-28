"""Check one controller-pinned metadata receipt, never media, scores or a panel."""

from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
import re
import sys


REVISION = 'bf48acaa4920990af3dd2a511ea88e63354df305'
INVENTORY = 'e7c0c3b204eef989c1a11cf5879b3bb6b808b700d835d753f70d10744a691e92'
ROLES = {'real': 0, 'HunyuanVideo': 1, 'Wan2.1': 1}
BLIND = ('history', 'sealed', 'cross_split', 'exact_bytes', 'near_duplicate', 'lineage_reuse')
LIMIT = 1024 * 1024


class Refused(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Refused(reason)


def sealed(value):
    return isinstance(value, str) and bool(re.fullmatch('[0-9a-f]{64}', value)) and len(set(value)) > 1


def fields(record, group, names):
    require(isinstance(record, dict), group)
    expected = names.split()
    for key in expected:
        require(key in record, group + '.' + key)
        if key.endswith('_sha256'):
            require(sealed(record[key]), group + '.' + key)
    require(len(record) == len(expected), group + '.extra')
    return record


def unique_object(items):
    record = dict(items)
    require(len(record) == len(items), 'json.duplicate')
    return record


def reject_number(value):
    raise Refused('json.non_integer')


def parse_integer(value):
    require(len(value) <= 20, 'json.integer_range')
    number = int(value)
    require(-(2**63) < number < 2**63, 'json.integer_range')
    return number


def check_source(record):
    auth = fields(record['authorization'], 'authorization',
                  'scope purpose approval_sha256 inventory_sha256 membership_sha256 selected_member_sha256 selected_role')
    require(auth['scope'] == 'single-chain-metadata' and auth['purpose'] == 'preflight-only', 'authorization.scope')
    require(auth['inventory_sha256'] == INVENTORY, 'authorization.inventory')
    source = fields(record['source'], 'source',
                    'dataset revision split unassigned ancestor_sha256 content_cluster_sha256 member_id_sha256 '
                    'source_receipt_sha256 file_sha256 role label')
    require(source['dataset'] == 'AIGVDBench' and source['revision'] == REVISION, 'source.version')
    require(source['split'] in ('train', 'val', 'train+val') and source['unassigned'] is True, 'source.split')
    role = source['role']
    require(isinstance(role, str) and role in ROLES and type(source['label']) is int
            and source['label'] == ROLES[role], 'source.role')
    require(auth['selected_member_sha256'] == source['member_id_sha256'] and auth['selected_role'] == role,
            'authorization.selection')
    rights = fields(record['rights'], 'rights',
                    'scope granted member_id_sha256 upstream_rights_sha256 output_rights_sha256')
    require(rights['granted'] is True and rights['scope'] == auth['scope']
            and rights['member_id_sha256'] == source['member_id_sha256'], 'rights.binding')
    blind = fields(record['blind'], 'blind', 'ledger_sha256 receipt_sha256 ancestor_sha256 content_cluster_sha256 '
                   'file_sha256 ' + ' '.join(BLIND))
    for key in ('ancestor_sha256', 'content_cluster_sha256', 'file_sha256'):
        require(blind[key] == source[key], 'blind.' + key)
    for check in BLIND:
        require(blind[check] == 'clear', 'blind.' + check)
    return source


def check_lineage(lineage, source):
    if source['role'] == 'real':
        fields(lineage, 'lineage', 'mode capture_verified mother_id_sha256 original_sha256 receipt_sha256')
        require(lineage['mode'] == 'capture' and lineage['capture_verified'] is True, 'lineage.capture')
        original = lineage['original_sha256']
    else:
        fields(lineage, 'lineage', 'mode generator version_sha256 submission_sha256 task_id_sha256 '
               'first_output_sha256 receipt_sha256')
        require(lineage['mode'] == 'T2V' and lineage['generator'] == source['role'], 'lineage.generator')
        original = lineage['first_output_sha256']
        require(len({lineage['task_id_sha256'], lineage['submission_sha256'], original}) == 3, 'lineage.task')
    require(original == source['file_sha256'], 'lineage.first_bytes')


def rational(native, key):
    value = native[key]
    require(isinstance(value, str) and re.fullmatch(r'[1-9][0-9]{0,11}/[1-9][0-9]{0,11}', value),
            'native.' + key)
    return Fraction(value)


def check_native(native, source):
    fields(native, 'native', 'stage media_sha256 probe_sha256 encoding_history_sha256 width height sar rotation '
           'constant_format codec pixel_format fps time_base pts_source pts frame_count last_duration_ticks')
    require(native['stage'] == 'first-output' and native['media_sha256'] == source['file_sha256'], 'native.binding')
    for key in ('width', 'height', 'frame_count', 'last_duration_ticks'):
        require(type(native[key]) is int and native[key] > 0, 'native.' + key)
    rational(native, 'sar')
    require(native['constant_format'] is True and type(native['rotation']) is int
            and native['rotation'] in (0, 90, 180, 270), 'native.geometry')
    require(native['codec'] in ('h264', 'hevc', 'vp9', 'av1') and isinstance(native['pixel_format'], str)
            and re.fullmatch(r'yuv(420|422|444)p(10le)?|yuvj420p', native['pixel_format']), 'native.encoding')
    rate, unit = rational(native, 'fps'), rational(native, 'time_base')
    pts = native['pts']
    require(native['pts_source'] == 'frame.pts' and isinstance(pts, list) and len(pts) == native['frame_count']
            and len(pts) >= 9 and all(type(stamp) is int for stamp in pts)
            and all(first < second for first, second in zip(pts, pts[1:])), 'native.pts')
    span = pts[-1] - pts[0]
    require(rate * unit * (span + native['last_duration_ticks']) == len(pts), 'native.rate')
    require(span * unit >= 1, 'native.span')
    ordinals = {bisect_right(pts, pts[0] + Fraction(step, 8) / unit) - 1 for step in range(8)}
    require(len(ordinals) == 8, 'native.window')


def result(reason):
    return dict(status='STOP' if reason else 'METADATA_OK_STOP', reason=reason, admitted_sources=0,
                training_allowed=False, panel_access=False, calibration_allowed=False, media_access=False,
                platform_access=False)


def inspect_one(payload, controller_sha256=None):
    """The expected raw-byte hash must come from an independent, trusted controller."""
    try:
        require(sealed(controller_sha256), 'controller.seal')
        require(isinstance(payload, bytes) and 0 < len(payload) <= LIMIT, 'payload.size')
        require(sha256(payload).hexdigest() == controller_sha256, 'controller.mismatch')
        record = json.loads(payload.decode('utf-8'), object_pairs_hook=unique_object, parse_int=parse_integer,
                            parse_float=reject_number, parse_constant=reject_number)
        fields(record, 'receipt', 'schema authorization source rights blind lineage native')
        require(record['schema'] == 'retention-b/native-1', 'receipt.schema')
        source = check_source(record)
        check_lineage(record['lineage'], source)
        check_native(record['native'], source)
    except Refused as error:
        return result(str(error))
    except (ValueError, RecursionError):
        return result('json.invalid')
    return result(None)


def run(arguments, stream):
    if len(arguments) != 2 or arguments[0] != '--controller-sha256' or not sealed(arguments[1]):
        return result('controller.seal')
    try:
        payload = stream.read(LIMIT + 1)
    except (OSError, ValueError):
        return result('payload.unreadable')
    return inspect_one(payload, arguments[1])


if __name__ == '__main__':
    outcome = run(sys.argv[1:], sys.stdin.buffer)
    print(json.dumps(outcome, sort_keys=True))
    sys.exit(0 if outcome['status'] == 'METADATA_OK_STOP' else 2)
