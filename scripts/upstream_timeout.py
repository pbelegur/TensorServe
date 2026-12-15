"""Inject a delayed upstream into a dedicated Compose project, then restore it."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[1]
def run(args):
    if not args.project.startswith('docinfer-exp-'): raise ValueError('project must start docinfer-exp-')
    prefix=['docker','compose','-p',args.project,'--profile','gpu']
    def command(argv, env=None):
        return subprocess.run(argv,cwd=ROOT,env=env,check=True,capture_output=True,text=True,timeout=120).stdout.strip()
    original=os.environ.copy(); proxy=args.project+'-delay'; started=False; gateway_changed=False
    try:
        image=command(prefix+['images','-q','gateway']).splitlines()[0]
        command(['docker','run','-d','--name',proxy,'--network',args.project+'_default','-e',f'DOCINFER_FAULT_DELAY={args.delay}','-v',str(ROOT/'scripts')+':/fault:ro','--entrypoint','uvicorn',image,'fault_proxy:app','--app-dir','/fault','--host','0.0.0.0','--port','8000'])
        started=True
        fault_env={**original,'DOCINFER_UPSTREAM':f'http://{proxy}:8000','DOCINFER_TIMEOUT':str(args.timeout)}
        gateway_changed=True
        command(prefix+['up','-d','--no-deps','--force-recreate','gateway'],fault_env)
        with httpx.Client(timeout=10) as client:
            deadline=time.monotonic()+args.ready_timeout
            while True:
                try:
                    if client.get(args.url+'/ready').status_code==200: break
                except httpx.HTTPError: pass
                if time.monotonic()>=deadline: raise TimeoutError('gateway did not become ready')
                time.sleep(.5)
            before=client.get(args.url+'/metrics').text
            start=time.monotonic()
            r=client.post(args.url+'/v1/summarize',json={'text':'Synthetic timeout probe.'},headers={'X-API-Key':original.get('DOCINFER_API_KEY','')},timeout=args.delay+10)
            after=client.get(args.url+'/metrics').text
            evidence=command(prefix+['exec','-T','gateway','python','-c',f"import urllib.request; print(urllib.request.urlopen('http://{proxy}:8000/fault-status').read().decode())"],fault_env)
            delayed=json.loads(evidence)['delayed_requests']
            result={'scenario':'delayed_upstream','status':r.status_code,'seconds':time.monotonic()-start,'delayed_requests':delayed,'metrics_before':before,'metrics_after':after,'fault_observed':r.status_code in (502,504) and delayed>0,'recovery':'pending_restore'}
    finally:
        try:
            if gateway_changed: command(prefix+['up','-d','--no-deps','--force-recreate','gateway'],original)
        finally:
            if started: command(['docker','rm','-f',proxy])
    with httpx.Client(timeout=3) as client:
        deadline=time.monotonic()+args.ready_timeout
        while time.monotonic()<deadline:
            try:
                if client.get(args.url+'/ready').status_code==200: result['recovery']='ready'; break
            except httpx.HTTPError: pass
            time.sleep(.5)
    result['passed']=result['fault_observed'] and result['recovery']=='ready'; result['origin']='measured'
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if not result['passed']: raise RuntimeError('timeout or recovery not observed')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--project',required=True);p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--delay',type=float,default=10);p.add_argument('--timeout',type=float,default=2);p.add_argument('--ready-timeout',type=int,default=120);p.add_argument('--output',required=True)
    a=p.parse_args()
    if not 0<a.timeout<a.delay<=60 or a.ready_timeout<1: p.error('require 0 < timeout < delay <= 60')
    try: run(a)
    except Exception as exc:
        Path(a.output).write_text(json.dumps({'origin':'measured','scenario':'delayed_upstream','passed':False,'error_type':type(exc).__name__},indent=2)+'\n',encoding='utf-8')
        raise
