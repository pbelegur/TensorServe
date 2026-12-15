"""Bounded HTTP fault probes. Use only against an isolated test deployment."""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
import httpx

async def execute(scenario, client, url, count, timeout):
    headers={'X-API-Key':os.getenv('DOCINFER_API_KEY','')}
    payload={'text':'Synthetic DocInfer fault probe.'}
    async def request():
        try:
            result=await client.post(url.rstrip('/')+'/v1/summarize',json=payload,headers=headers,timeout=timeout)
            return str(result.status_code)
        except httpx.TimeoutException: return 'timeout'
        except httpx.HTTPError: return 'transport_error'
    async def status(path):
        try:
            r=await client.get(url.rstrip('/')+path,timeout=2)
            return r.status_code, r.text if path=='/metrics' and r.status_code==200 else None
        except httpx.HTTPError: return 'unavailable',None
    before,_=await status('/ready')
    _,metrics_before=await status('/metrics')
    if scenario in ('overload','queue-saturation'):
        statuses=await asyncio.gather(*(request() for _ in range(count)))
        result={'scenario':scenario,'statuses':statuses,'successes':statuses.count('200'),'rejected':statuses.count('429'),'failures':sum(s!='200' for s in statuses),'fault_observed':statuses.count('429')>0}
    elif scenario=='timeout':
        outcome=await request(); result={'scenario':scenario,'status':outcome,'observed_timeout':outcome=='timeout','fault_observed':outcome=='timeout','scope':'client timeout; upstream timeout not established'}
    elif scenario=='cancellation':
        task=asyncio.create_task(request()); await asyncio.sleep(min(timeout,.05)); task.cancel()
        try: await task; cancelled=False
        except asyncio.CancelledError: cancelled=True
        result={'scenario':scenario,'client_cancelled':cancelled,'server_cancellation':'unverified','fault_observed':cancelled}
    else: raise ValueError('unknown scenario')
    start=time.monotonic(); recovery=None
    for _ in range(20):
        ready,_=await status('/ready')
        if ready==200: recovery=time.monotonic()-start; break
        await asyncio.sleep(.1)
    _,metrics_after=await status('/metrics')
    result.update({'readiness_before':before,'recovery_seconds':recovery,'metrics_before':metrics_before,'metrics_after':metrics_after,'passed':before==200 and recovery is not None and result['fault_observed']})
    return result

async def pressure(client,url,count,timeout,mib):
    script=Path(__file__).with_name('gpu_hold.py')
    proc=await asyncio.create_subprocess_exec(sys.executable,str(script),'--mib',str(mib),'--seconds','30',stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
    try:
        line=await asyncio.wait_for(proc.stdout.readline(),timeout=20)
        if not line: raise RuntimeError('pressure process did not allocate GPU memory')
        allocation=json.loads(line)
        result=await execute('overload',client,url,count,timeout)
        result['scenario']='gpu-pressure'; result['allocation']=allocation
        result['note']='Bounded live allocation; not an OOM experiment.'
    finally:
        if proc.returncode is None:
            try: proc.terminate()
            except ProcessLookupError: pass
        await proc.communicate()
    try: result['readiness_after_cleanup']=(await client.get(url.rstrip('/')+'/ready',timeout=2)).status_code
    except httpx.HTTPError: result['readiness_after_cleanup']='unavailable'
    result['passed']=result['readiness_before']==200 and result['readiness_after_cleanup']==200 and result['successes']>0
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=['overload','queue-saturation','timeout','cancellation','gpu-pressure'],required=True)
    p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--count',type=int,default=32); p.add_argument('--timeout',type=float,default=0.1)
    p.add_argument('--mib',type=int,default=64); p.add_argument('--output',required=True)
    a=p.parse_args()
    if not 1<=a.count<=256 or not 0<a.timeout<=30 or not 1<=a.mib<=512: p.error('probe limits exceeded')
    try:
        if a.scenario=='gpu-pressure':
            async def run_pressure():
                async with httpx.AsyncClient() as client: return await pressure(client,a.url,a.count,a.timeout,a.mib)
            result=asyncio.run(run_pressure())
        else:
            async def run():
                async with httpx.AsyncClient() as client: return await execute(a.scenario,client,a.url,a.count,a.timeout)
            result=asyncio.run(run())
    except Exception as exc:
        result={'scenario':a.scenario,'passed':False,'error_type':type(exc).__name__}
    result['origin']='measured'
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if not result.get('passed'): raise SystemExit(1)

if __name__=='__main__': main()
