"""Explicit live restart experiment for an isolated DocInfer Compose project."""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path
import httpx

async def compose(project, *args):
    proc = await asyncio.create_subprocess_exec('docker','compose','-p',project,*args,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
    try:
        out,err=await asyncio.wait_for(proc.communicate(),timeout=60)
    except asyncio.TimeoutError:
        proc.kill(); await proc.wait(); raise RuntimeError('docker compose timed out')
    if proc.returncode: raise RuntimeError(f'docker compose failed ({proc.returncode}): {err.decode(errors="replace")[:500]}')
    return out.decode(errors='replace')

async def execute(args):
    if not args.project.startswith('docinfer-exp-'):
        raise ValueError('use an isolated project name starting docinfer-exp-')
    health=[]; results=[]; start=time.monotonic(); recovery=None; killed=False
    headers={'X-API-Key':os.getenv('DOCINFER_API_KEY','')}
    async with httpx.AsyncClient(timeout=3) as client:
        try: metrics_before=(await client.get(args.url+'/metrics')).text
        except httpx.HTTPError: metrics_before=None
        async def probe():
            while True:
                try: status=(await client.get(args.url+'/ready')).status_code
                except httpx.HTTPError: status='transport_error'
                health.append({'seconds':time.monotonic()-start,'status':status})
                await asyncio.sleep(.25)
        async def traffic():
            while time.monotonic()-start < args.duration:
                try:
                    response=await client.post(args.url+'/v1/summarize',json={'text':'Synthetic failure experiment document.'},headers=headers)
                    results.append(response.status_code)
                except httpx.TimeoutException: results.append('timeout')
                except httpx.HTTPError: results.append('transport_error')
                await asyncio.sleep(.1)
        probe_task=asyncio.create_task(probe()); traffic_task=asyncio.create_task(traffic())
        try:
            await asyncio.sleep(args.kill_after)
            # Always attempt a restart if the kill was attempted, including cancellation.
            killed=True
            await compose(args.project,'kill','vllm')
            await asyncio.sleep(args.downtime)
            await compose(args.project,'start','vllm')
            killed=False; restarted=time.monotonic()
            deadline=restarted+args.recovery_timeout
            while time.monotonic()<deadline:
                try:
                    if (await client.get(args.url+'/ready')).status_code==200:
                        recovery=time.monotonic()-restarted; break
                except httpx.HTTPError: pass
                await asyncio.sleep(.5)
            await traffic_task
        finally:
            if killed:
                try: await compose(args.project,'start','vllm')
                except Exception: pass
            for task in (probe_task,traffic_task): task.cancel()
            await asyncio.gather(probe_task,traffic_task,return_exceptions=True)
        try: metrics_after=(await client.get(args.url+'/metrics')).text
        except httpx.HTTPError: metrics_after=None
    success=sum(s==200 for s in results)
    return {'scenario':'vllm_kill_restart','results':results,'successes':success,'failures':len(results)-success,'error_rate':(len(results)-success)/len(results) if results else None,'readiness':health,'recovery_seconds':recovery,'metrics_before':metrics_before,'metrics_after':metrics_after,'passed':recovery is not None and bool(results) and success>0}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--project',required=True); p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--duration',type=float,default=30); p.add_argument('--kill-after',type=float,default=3); p.add_argument('--downtime',type=float,default=2); p.add_argument('--recovery-timeout',type=float,default=120); p.add_argument('--output',required=True)
    a=p.parse_args()
    if min(a.duration,a.kill_after,a.recovery_timeout)<=0 or a.downtime<0 or a.kill_after>=a.duration: p.error('invalid timing')
    result=asyncio.run(execute(a)); result['origin']='measured'; Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if result['recovery_seconds'] is None: raise SystemExit('backend did not recover before deadline')

if __name__=='__main__': main()
