"""Synthetic restart simulation; no Docker container or GPU is touched."""
import asyncio
from types import SimpleNamespace
import httpx
import scripts.fault_restart as fault

def test_simulated_restart(monkeypatch):
    state={'up':True,'actions':[]}
    async def compose(project, *args):
        state['actions'].append(args[0]); state['up'] = args[0] != 'kill'
        return ''
    def response(request):
        return httpx.Response(200 if state['up'] else 503, json={'status':'synthetic'})
    original=httpx.AsyncClient
    monkeypatch.setattr(fault, 'compose', compose)
    monkeypatch.setattr(fault.httpx, 'AsyncClient', lambda **kwargs: original(transport=httpx.MockTransport(response), **kwargs))
    args=SimpleNamespace(project='docinfer-exp-fixture',url='http://test',duration=.15,kill_after=.02,downtime=.02,recovery_timeout=1)
    result=asyncio.run(fault.execute(args))
    assert state['actions']==['kill','start']
    assert result['recovery_seconds'] is not None and result['successes']>0

def test_rejects_non_isolated_project():
    args=SimpleNamespace(project='production')
    try:
        asyncio.run(fault.execute(args))
    except ValueError:
        return
    raise AssertionError('non-isolated project accepted')
