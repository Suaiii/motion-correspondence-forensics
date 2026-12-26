"""Fail-closed in-memory metadata checks. No media reader, panel loader or training permission."""

from fractions import Fraction
from hashlib import sha256
import json
import re


SIZES = {'calibration': 400, 'primary': 1000, 'sensitivity': 1000}
ROLES = {'real': 0, 'HunyuanVideo': 1, 'Wan2.1': 1}
EXCLUSIONS = ('ancestor', 'mother', 'content', 'media')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def sealed(value):
    return text(value) and bool(re.fullmatch('[0-9a-f]{64}', value)) and len(set(value)) > 1


def native(record):
    fmt = record['native']
    pts = fmt['pts']
    need(fmt['verified'] is True and all(type(fmt[key]) is int and fmt[key] > 0 for key in ('width', 'height'))
         and text(fmt['codec']) and text(fmt['pixel_format']) and sealed(fmt['probe_sha256']), 'Native probe')
    need(isinstance(pts, list) and len(pts) >= 8 and all(type(tick) is int for tick in pts), 'Native PTS')
    need(text(fmt['fps']) and text(fmt['time_base']), 'Native time base')
    rate, unit = Fraction(fmt['fps']), Fraction(fmt['time_base'])
    need(rate > 0 and unit > 0 and all((end - start) * unit * rate == 1
                                       for start, end in zip(pts, pts[1:])), 'Native timing inconsistent')
    return fmt['width'], fmt['height'], rate, fmt['codec'], fmt['pixel_format']


def validate(manifest, ticket, excluded):
    """The future controller supplies an external, trusted, digest-bound metadata ticket and exclusion sets."""
    if not isinstance(ticket, dict) or ticket.get('authorized') is not True or ticket.get('scope') != 'metadata-only':
        raise PermissionError('No controller authorization for metadata')
    need(ticket['manifest_sha256'] == digest(manifest) and ticket['exclusions_sha256'] == digest(excluded)
         and ticket['blind_clear'] is True and sealed(ticket['blind_receipt_sha256']), 'Missing blind clearance')
    need(set(excluded) == set(EXCLUSIONS), 'Exclusion ledger')
    seen = {}
    for field in EXCLUSIONS:
        items = excluded[field]
        valid = sealed if field in ('content', 'media') else text
        need(isinstance(items, list) and items and all(map(valid, items)), 'Empty or invalid exclusion set')
        seen[field] = set(items)
    need(set(manifest) == set(SIZES), 'Missing independent split')
    names, jobs, inputs = set(), set(), set()
    for split, size in SIZES.items():
        panel = manifest[split]
        name = panel['id']
        need(text(name) and name.startswith('fresh-') and name not in names
             and not re.search('989|993|187|dev|reserve|final|test|legacy', name, re.I)
             and panel['unexposed'] is True and panel['purpose'] == split, 'Old, reserved or repeated panel')
        names.add(name)
        groups = panel['groups']
        need(isinstance(groups, list) and len(groups) == size, 'Incorrect independent sample size')
        for group in groups:
            for field in ('ancestor', 'mother'):
                identity = group[field]
                need(text(identity) and identity not in seen[field], f'{field} overlap')
                seen[field].add(identity)
            source = group['source_sha256']
            need(sealed(source) and source not in inputs and source not in seen['media']
                 and text(group['origin']) and group['real_capture_verified'] is True, 'Source provenance')
            inputs.add(source)
            roles = group['roles']
            need(set(roles) == ({'real'} if split == 'calibration' else set(ROLES)), 'Incomplete pairing')
            formats, processing = set(), set()
            for role, row in roles.items():
                need(type(row['label']) is int and row['label'] == ROLES[role] and row['role'] == role
                     and row['mother'] == group['mother'] and row['ancestor'] == group['ancestor'], 'Role identity')
                need(row['licensed'] is True and sealed(row['rights_sha256']) and row['chain_verified'] is True
                     and sealed(row['chain_sha256']) and sealed(row['processing_sha256']), 'Rights or processing chain')
                for field in ('content', 'media'):
                    value = row[field]
                    need(sealed(value) and value not in seen[field], f'{field} overlap')
                    if field == 'media':
                        need(value not in inputs or (role == 'real' and value == source), 'Reused source bytes')
                    seen[field].add(value)
                formats.add(native(row))
                processing.add(row['processing_sha256'])
                need(row['source_sha256'] == source, 'Source link')
                if role != 'real':
                    job = row['task_id']
                    first = row['first_output_sha256']
                    need(row['mode'] == 'T2V' and text(job) and job not in jobs and sealed(row['submission_sha256'])
                         and sealed(first) and first not in inputs and (first not in seen['media'] or first == row['media']),
                         'Submission / first output')
                    jobs.add(job)
                    inputs.add(first)
            need(len(formats) == len(processing) == 1, 'No common native support or symmetric downstream processing')
    return dict(metadata_valid=True, sizes=dict(SIZES), training_allowed=False, panel_access=False)


def inspect_manifest(manifest, ticket=None, excluded=None):
    try:
        return validate(manifest, ticket, excluded)
    except (KeyError, TypeError, ValueError, AttributeError, PermissionError, ZeroDivisionError) as error:
        return dict(metadata_valid=False, reason=str(error), training_allowed=False, panel_access=False)
