import asyncio
import httpx
import scripts.fault_proxy as proxy

def test_synthetic_proxy_delay_and_forward(monkeypatch):
    monkeypatch.setenv('DOCINFER_FAULT_DELAY','0')
    original=httpx.AsyncClient
    def upstream(*args,**kwargs):
        return original(transport=httpx.MockTransport(lambda req: httpx.Response(503,content=b'synthetic')),**kwargs)
    monkeypatch.setattr(proxy.httpx,'AsyncClient',upstream)
    async def run():
        async with original(transport=httpx.ASGITransport(app=proxy.app),base_url='http://test') as client:
            result=await client.post('/v1/chat/completions',json={'text':'synthetic'})
            assert result.status_code==503 and result.text=='synthetic'
    asyncio.run(run())
