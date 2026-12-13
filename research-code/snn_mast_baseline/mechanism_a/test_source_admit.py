"""Exercise the real ffprobe interface and negative lineage paths with tiny fixtures."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from core import read, sha
from source_admit import inspect


def main(config, historical):
    policy=read(config)['source_protocol']; frozen=read(historical)
    assert not frozen['admitted'] and frozen['raw_hunyuan_archive_is_t2v'] and all(frozen[k] is None for k in ('source_video_input_link','generation_job_receipt','first_export_receipt'))
    with TemporaryDirectory(prefix='mechanism-a-source-') as tmp:
        path=Path(tmp)
        def file(name): return dict(path=name,sha256=sha(path/name))
        def record(name,obj): (path/name).write_text(json.dumps(obj));return file(name)
        for name, filt, duration in [('real.mp4','testsrc2=size=64x64:rate=24','1.125'),('export.mp4','smptebars=size=64x64:rate=24','1.125'),('short.mp4','smptebars=size=64x64:rate=24','0.9167')]:
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',filt,'-t',duration,'-an','-c:v','libx264','-threads','1','-vf','setsar=1',
                            '-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',str(path/name)],check=True)
        source,export=file('real.mp4'),file('export.mp4')
        task=dict(mode='video_conditioned_redraw',task_id='fixture-task',model_version='fixture',seed=1,prompt_sha256='1'*64,
                  submitted_video_sha256=source['sha256'],first_export_sha256=export['sha256'],export_ordinal=1,reencoded=False,
                  submitted_at='2026-01-01T00:00:00Z',first_export_at='2026-01-01T00:00:01Z')
        ledger={k:[] for k in ('train','calibration','test','reserved','previously_exposed')};ledger['approved_development']=['fixture']
        history=dict(comparable_encoding_history=True,encoder_history_match_basis='Same fixture encoding command',motion_stratum='medium',motion_measurement_method='Fixture only',
                     media={k:dict(media_sha256=v['sha256'],encoding_history=['fixture libx264'],native_window=True,motion_stratum='medium') for k,v in [('source',source),('first_export',export)]})
        doc=dict(schema_version=1,fixture=True,ancestor_id='fixture',split='development',source=dict(**source,window_start_seconds='0/1'),first_export=dict(**export,window_start_seconds='0/1'),
                 task_record=record('task.json',task),isolation=record('isolate.json',ledger),encoding_motion_record=record('history.json',history))
        positive=inspect(doc,path,policy); assert positive['qualified'] and not positive['opens_propagation'], positive
        mutations={}
        def reject(name, mutation, expected):
            x=inspect(mutation,path,policy); assert not x['qualified'] and expected in x['missing_or_failed'],x
            mutations[name]=x['missing_or_failed']
        cut=copy.deepcopy(doc); cut['first_export']['window_start_seconds']='1/48';reject('pts',cut,'rational_pts_brackets_differ')
        cut=copy.deepcopy(doc); cut['first_export']=dict(**file('short.mp4'),window_start_seconds='0/1');reject('incomplete_physical_window',cut,'first_export_native_window_without_support')
        cut=copy.deepcopy(doc);cut['ancestor_id']='collision';cut['isolation']=record('leak.json',dict(**{k:v for k,v in ledger.items() if k not in ('approved_development','reserved')},approved_development=['collision'],reserved=['collision']));reject('isolation',cut,'ancestor_isolation_not_demonstrated')
        cut=copy.deepcopy(doc);cut['task_record']=record('t2v.json',dict(task,mode='text_to_video',submitted_video_sha256=None));reject('prompt_only',cut,'submitted_video_binding')
        cut=copy.deepcopy(doc);cut['task_record']=record('transcoded.json',dict(task,reencoded=True,export_ordinal=2));reject('later_transcoded_export',cut,'first_export_binding')
        cut=copy.deepcopy(doc);cut['source']['sha256']='f'*64;reject('content_digest',cut,'real_source_byte_hash_differs')
        no_chain=inspect(dict(schema_version=1,split='development',source={},first_export={}),path,policy)
        assert not no_chain['qualified'] and 'task_record_file_or_sha256_missing' in no_chain['missing_or_failed']
        print(json.dumps(dict(real_new_candidates_checked=0,real_qualified=0,known_negative_control=dict(historical_sha256=sha(historical),verdict='rejected',
              missing=['source_video_input_link','generation_job_receipt','first_export_receipt','comparable_encoding_history','matched_motion_stratum'],geometry=[
                  [frozen['assets'][k]['meta'][s] for s in ('width','height')] for k in ('real','HunyuanVideo')]),
              fixture_positive=positive,fixture_rejections=mutations,known_negative_missing_evidence_replay=no_chain['missing_or_failed']),indent=2))


if __name__=='__main__': main(*(Path(p) for p in sys.argv[1:]))
