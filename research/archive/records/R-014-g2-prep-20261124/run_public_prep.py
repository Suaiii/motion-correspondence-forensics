"""Finite, resumable G2 preparation job. No training, no final-set inference."""
import concurrent.futures, json, subprocess, sys, datetime, threading
from pathlib import Path
from download_public import download, ROOT, RUN

PY='/root/miniconda3/bin/python'
lock=threading.Lock()
state={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'scope':'Public downloads, hashes, final sealing, one-anchor engineering smoke only',
       'DF26':'not_authorized_by_user; not attempted',
       'closed_source_aigvd':'source/index mapping unresolved; not downloaded', 'tasks':{}}

def update(name,status,**fields):
    with lock:
        state['tasks'][name]={'status':status,**fields,'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        tmp=RUN/'PREP_STATUS.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(RUN/'PREP_STATUS.json')
    print('TASK',name,status,flush=True)

def command(script,*args,log):
    with (RUN/log).open('a') as out:
        subprocess.run([PY,str(RUN/script),*args],stdout=out,stderr=subprocess.STDOUT,check=True)

def model(name,repo,target,revision,names=None):
    phase=name
    update(name,'running')
    try:
        download(repo,target,names=names,revision=revision)
        update(name,'complete',receipt=str(ROOT/target/'RECEIPT.json'))
        if name=='Wan':
            phase='empty_prompt'
            update('empty_prompt','running')
            command('prepare_smoke.py','embeddings',log='empty_prompt.log')
            update('empty_prompt','complete',receipt=str(ROOT/target/'EMPTY_PROMPT_RECEIPT.json'))
            phase='V_P_smoke'
            update('V_P_smoke','running')
            command('prepare_smoke.py','variants',log='smoke_variants.log')
            update('V_P_smoke','complete',receipt=str(ROOT/'runs/g2_smoke_20261124/SMOKE_RESULT.json'))
    except Exception as e:
        update(phase,'failed',error=type(e).__name__+': '+str(e)[:500])
        # Downstream stages are not retried after an OOM or numerical failure.

def finals():
    update('public_finals','running')
    try:
        command('download_finals.py',log='download_finals.log')
        for name in ['kivi','open_seedance2']:
            p=ROOT/'data/final_sealed'/name/'SEAL_RECEIPT.json'
            assert p.exists() and not p.stat().st_mode&0o222, name+' not sealed'
        update('public_finals','complete',receipt=str(ROOT/'data/final_sealed/SEAL_LOG.md'))
    except Exception as e:update('public_finals','failed',error=type(e).__name__+': '+str(e)[:500])

def dev():
    update('mapped_aigvd','running')
    try:
        command('aigvd_subset.py','--download',log='aigvd_download.log')
        update('mapped_aigvd','complete_for_selected_1000_only',receipt=str(ROOT/'data/dev_test/aigvdbench/RECEIPT.json'))
    except Exception as e:update('mapped_aigvd','failed',error=type(e).__name__+': '+str(e)[:500])

if __name__=='__main__':
    # Process-level lock prevents concurrent resumptions writing the same payloads.
    import fcntl
    singleton=(RUN/'prep.lock').open('w');fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[
          pool.submit(model,'Wan','Wan-AI/Wan2.1-T2V-1.3B-Diffusers','models/wan21_t2v_1.3b',
                      '0fad780a534b6463e45facd96134c9f345acfa5b'),
          pool.submit(model,'DINOv3','timm/vit_large_patch16_dinov3.lvd1689m','models/dinov3_vitl16',
                      '30c1109559f65dea34316b0d4842d35c5771fe11',['model.safetensors','config.json']),
          pool.submit(model,'CaDet','Jack97/CaDet','models/cadet','e6a58309380b2fa2a3572a535fd63202157a1210'),
          pool.submit(finals),pool.submit(dev)]
        for future in futures:future.result()
    state['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    update('runner','finished_check_individual_statuses')
