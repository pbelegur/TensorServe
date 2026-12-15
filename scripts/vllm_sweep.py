"""One-variable-at-a-time engine sweeps on an explicitly isolated Compose project."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

BASE={'GPU_MEMORY_UTILIZATION':'0.80','MAX_BATCHED_TOKENS':'4096','PREFIX_CACHE_FLAG':'--enable-prefix-caching'}
def plan():
    result=[('baseline',dict(BASE))]
    for key, values in [('GPU_MEMORY_UTILIZATION',['0.70','0.85']),('MAX_BATCHED_TOKENS',['2048','8192']),('PREFIX_CACHE_FLAG',['--no-enable-prefix-caching'])]:
        for value in values: result.append((key.lower()+'_'+value.replace('--','').replace('.','_'),{**BASE,key:value}))
    return result

def run(args):
    if not args.project.startswith('docinfer-exp-'): raise ValueError('project must start docinfer-exp-')
    if args.ready_timeout < 1: raise ValueError('ready timeout must be positive')
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    prefix=['docker','compose','-p',args.project,'--profile','gpu']
    original=os.environ.copy()
    try:
        for name,config in plan():
            env={**original,**config,'DOCINFER_MODEL':args.model,'MODEL_REVISION':args.revision}
            subprocess.run(prefix+['up','-d','--no-deps','--force-recreate','vllm'],env=env,check=True,timeout=600)
            deadline=time.monotonic()+args.ready_timeout
            while True:
                probe=subprocess.run(prefix+['exec','-T','gateway','python','-c',"import urllib.request; urllib.request.urlopen('http://vllm:8000/health',timeout=2)"],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
                if probe.returncode==0: break
                if time.monotonic()>=deadline: raise TimeoutError('vLLM did not become ready: '+name)
                time.sleep(5)
            dtype={'half':'float16','float16':'float16','bfloat16':'bfloat16','float':'float32','float32':'float32'}.get(env.get('MODEL_DTYPE','half'))
            if dtype is None: raise ValueError('unsupported MODEL_DTYPE for sweep')
            cmd=prefix+['exec','-T','gateway','python','benchmarks/memory_sweep.py','--model',args.model,'--revision',args.revision,'--dtype',dtype,'--engine-config',json.dumps({**config,'model':args.model,'revision':args.revision,'dtype':dtype}),'--output','-']
            measurement=subprocess.run(cmd,env=env,check=True,capture_output=True,text=True,timeout=1800)
            payload=json.loads(measurement.stdout)
            (output/(name+'.json')).write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    finally:
        # Restore the caller's service configuration; never remove their volumes.
        subprocess.run(prefix+['up','-d','--no-deps','--force-recreate','vllm'],env=original,check=True,timeout=600)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--project',required=True); p.add_argument('--output',required=True); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--revision',required=True); p.add_argument('--ready-timeout',type=int,default=600)
    run(p.parse_args())
