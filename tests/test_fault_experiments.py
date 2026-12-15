import asyncio
import httpx
from scripts.fault_experiments import execute, pressure

def test_synthetic_overload_and_cancellation():
    async def handler(request):
        await asyncio.sleep(.03)
        return httpx.Response(200 if request.url.path in ('/ready','/metrics') else 429)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result=await execute('overload',client,'http://synthetic',3,1)
            assert result['rejected']==3 and result['failures']==3
            assert result['passed'] and result['recovery_seconds'] is not None
            cancelled=await execute('cancellation',client,'http://synthetic',1,.001)
            assert cancelled['client_cancelled'] and cancelled['server_cancellation']=='unverified'
    asyncio.run(run())

def test_synthetic_pressure_cleanup(monkeypatch):
    class Stream:
        async def readline(self): return b'{"allocated_bytes":1024}\n'
    class Process:
        stdout=Stream(); stderr=None; returncode=None; terminated=False
        def terminate(self): self.terminated=True; self.returncode=0
        async def communicate(self): return (b'',b'')
    process=Process()
    async def launch(*args,**kwargs): return process
    monkeypatch.setattr(asyncio,'create_subprocess_exec',launch)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as client:
            result=await pressure(client,'http://synthetic',2,1,1)
            assert result['passed'] and result['readiness_after_cleanup']==200
    asyncio.run(run()); assert process.terminated
