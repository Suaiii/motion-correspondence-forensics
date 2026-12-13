"""Read-only source-to-first-export admission for an explicitly supplied candidate pair."""
import argparse
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import json
import re
import subprocess

from core import read, sha


HEX = re.compile(r'^[0-9a-f]{64}$')
GEOMETRY = ('width','height','sample_aspect_ratio','pix_fmt','rotation')
ENCODE = ('codec_name','profile','color_range','color_space','color_transfer','color_primaries')


def actual(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_frames','-show_entries',
                 'stream:frame=pts,pkt_pts',
                 '-of','json',str(path)],text=True))


def inspect(document, root, policy, *, probe=actual):
    errors=[]; verified={}
    def check(test, label):
        if not test: errors.append(label)
        return test
    def evidence(path, name):
        try:
            value=read(path)
            if isinstance(value,dict): return value
        except (OSError, ValueError):
            pass
        errors.append(name+'_record_invalid'); return {}
    def artifact(obj,name):
        if not isinstance(obj,dict) or not HEX.fullmatch(str(obj.get('sha256',''))) or not isinstance(obj.get('path'),str) or not obj['path']:
            errors.append(name+'_file_or_sha256_missing');return None
        f=(root/obj['path']).resolve()
        if not check(root.resolve() in f.parents and f.is_file(),name+'_file_unavailable'): return None
        if not check(sha(f)==obj['sha256'],name+'_byte_hash_differs'): return None
        verified[name]=obj['sha256']; return f
    if not check(document.get('schema_version')==policy['version'],'schema_version'):
        return dict(qualified=False,missing_or_failed=errors,verified_sha256=verified)
    ancestor=document.get('ancestor_id'); split=document.get('split')
    check(isinstance(ancestor,str) and bool(ancestor) and split=='development','development_ancestor_missing')
    isolation=artifact(document.get('isolation'),'isolation_ledger'); task=artifact(document.get('task_record'),'task_record')
    cert=artifact(document.get('encoding_motion_record'),'encoding_motion_record')
    src=artifact(document.get('source'),'real_source'); out=artifact(document.get('first_export'),'first_export')
    s,o=(document[k] if isinstance(document.get(k),dict) else {} for k in ('source','first_export'))
    if src and out:
        check(s['sha256']!=o['sha256'],'source_and_export_identical')
    if isolation:
        ledger=evidence(isolation,'isolation'); populations=('train','calibration','test','reserved','previously_exposed')
        check(all(isinstance(ledger.get(k),list) and all(isinstance(v,str) for v in ledger[k]) and ancestor not in ledger[k] and len(set(ledger[k]))==len(ledger[k]) for k in populations)
              and isinstance(ledger.get('approved_development'),list) and ancestor in ledger['approved_development'],'ancestor_isolation_not_demonstrated')
    if task:
        trace=evidence(task,'task')
        check(trace.get('mode') in ('video_conditioned_generation','video_conditioned_redraw') and bool(trace.get('task_id')) and bool(trace.get('model_version')) and type(trace.get('seed')) is int and HEX.fullmatch(str(trace.get('prompt_sha256',''))),'task_identity_or_not_video_conditioned')
        check(bool(s.get('sha256')) and trace.get('submitted_video_sha256')==s.get('sha256'),'submitted_video_binding')
        check(bool(o.get('sha256')) and trace.get('first_export_sha256')==o.get('sha256') and trace.get('export_ordinal')==1 and trace.get('reencoded') is False,'first_export_binding')
        try:
            a,b=(datetime.fromisoformat(trace[k].replace('Z','+00:00')) for k in ('submitted_at','first_export_at'))
            check(a.tzinfo and b.tzinfo and a<b,'task_timestamps_invalid')
        except (AttributeError,TypeError,KeyError,ValueError): errors.append('task_timestamps_invalid')
    if cert:
        log=evidence(cert,'encoding_motion')
        checked=log.get('media'); checked=checked if isinstance(checked,dict) else {}; entries=[checked[k] if isinstance(checked.get(k),dict) else {} for k in ('source','first_export')]
        check(all(e.get('media_sha256')==v.get('sha256') and bool(e.get('encoding_history')) and e.get('native_window') is True for e,v in zip(entries,(s,o))), 'encoding_history_or_native_window_missing')
        check(bool(log.get('encoder_history_match_basis')) and log.get('comparable_encoding_history') is True,'encoding_history_not_comparable')
        bucket=log.get('motion_stratum'); check(bucket in ('low','medium','high') and bool(log.get('motion_measurement_method')) and all(e.get('motion_stratum')==bucket for e in entries),'motion_stratum_unverified_or_different')
    if src and out:
        try:
            specs=[]; starts=[]
            for label,path,entry in [('source',src,s),('first_export',out,o)]:
                info=probe(path); m=info['streams'][0]; base=Fraction(m['time_base']); rate=Fraction(m['avg_frame_rate']); r=Fraction(m['r_frame_rate']); start=Fraction(entry['window_start_seconds'])
                pts=[Fraction(fr['pts'] if 'pts' in fr else fr['pkt_pts'])*base for fr in info['frames']]
                if not check(pts==sorted(set(pts)) and len(pts)>1 and rate==r and rate>0 and base>0,f'{label}_native_rate_or_pts_invalid'): continue
                grid=[start+Fraction(i,policy['window_targets_hz']) for i in range(policy['minimum_targets'])]
                end=start+Fraction(policy['minimum_targets'],policy['window_targets_hz'])
                if not check(pts[0]<=grid[0]<=grid[-1]<=pts[-1] and end<=pts[-1]+1/rate,f'{label}_native_window_without_support'): continue
                interior=[q for q in pts if start<=q<end]
                check(all(abs((b-a)-1/rate)<=base for a,b in zip(interior,interior[1:])),f'{label}_native_cadence_mismatch')
                # Compare native interpolation brackets, relative to the submitted physical window.
                from bisect import bisect_left
                def bracket(x):
                    j=bisect_left(pts,x)
                    return (pts[j]-start,pts[j]-start) if pts[j]==x else (pts[j-1]-start,pts[j]-start)
                m['rotation']=(next((d['rotation'] for d in m.get('side_data_list',[]) if 'rotation' in d),m.get('tags',{}).get('rotate',0)))
                m['rotation']=int(m['rotation'])%360
                geometry=tuple(m.get(k) for k in GEOMETRY); encoding=tuple(m.get(k) for k in ENCODE)
                check(all(v is not None and v not in ('N/A','unknown') for v in geometry+encoding),f'{label}_native_format_metadata_missing')
                specs.append((rate,tuple(map(bracket,grid)),geometry,encoding));starts.append(start)
            if len(specs)==2:
                check(starts[0]==starts[1],'physical_window_starts_differ')
                for i, failure in enumerate(('native_fps_differ','rational_pts_brackets_differ','native_geometry_differs','native_encoding_differs')):
                    check(specs[0][i]==specs[1][i],failure)
        except (KeyError,IndexError,TypeError,ValueError,ZeroDivisionError,subprocess.CalledProcessError): errors.append('media_probe_or_rational_pts_unavailable')
    if document.get('fixture') is True:
        decision='fixture_only'
    else:
        decision='development_pair_only' if not errors else 'rejected'
    return dict(qualified=not errors,decision=decision,opens_propagation=False,missing_or_failed=errors,verified_sha256=verified)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('config',type=Path);args=p.parse_args()
    print(json.dumps(inspect(read(args.manifest),args.manifest.resolve().parent,read(args.config)['source_protocol']),indent=2))


if __name__=='__main__': main()
