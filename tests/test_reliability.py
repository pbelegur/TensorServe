import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app.main import Admission, app, infer, settings
from app.circuit import CircuitBreaker, CircuitOpen

def test_retry_and_no_oom_retry(monkeypatch):
    monkeypatch.setattr(settings, 'backend', 'vllm')
    async def run(oom):
        calls = []
        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(503, text='out of memory' if oom else 'temporarily unavailable')
            return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(client=client)))
            if oom:
                with pytest.raises(HTTPException): await infer(request, 'x', 'summarize', 10)
                assert len(calls) == 1
            else:
                assert await infer(request, 'x', 'summarize', 10) == 'ok'
                assert len(calls) == 2
    asyncio.run(run(False)); asyncio.run(run(True))

def test_cancelled_waiter_releases_capacity():
    async def run():
        admission = Admission(1, 1)
        async with admission.enter():
            async def wait():
                async with admission.enter(): pass
            task = asyncio.create_task(wait())
            await asyncio.sleep(0)
            assert admission.admitted == 2
            task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
            assert admission.admitted == 1
        assert admission.admitted == 0
    asyncio.run(run())

def test_unavailable_upstream_readiness(monkeypatch):
    monkeypatch.setattr(settings, 'backend', 'vllm')
    with TestClient(app) as client:
        async def unavailable(*args, **kwargs):
            raise httpx.ConnectError('unavailable')
        monkeypatch.setattr(app.state.client, 'get', unavailable)
        assert client.get('/ready').status_code == 503

def test_request_deadline(monkeypatch):
    import app.main as gateway
    monkeypatch.setattr(settings, 'timeout', 0.05)
    async def slow(*args, **kwargs):
        await asyncio.sleep(0.5)
        return 'late'
    monkeypatch.setattr(gateway, 'infer', slow)
    with TestClient(app) as client:
        response = client.post('/v1/summarize', json={'text': 'synthetic'})
        assert response.status_code == 504
        assert response.headers['x-request-id']

def test_circuit_breaker_recovery():
    async def run():
        now = [0.0]
        breaker = CircuitBreaker(threshold=2, cooldown=5, clock=lambda: now[0])
        await breaker.acquire(); await breaker.failure()
        await breaker.acquire(); await breaker.failure()
        with pytest.raises(CircuitOpen): await breaker.acquire()
        now[0] = 5
        probe = await breaker.acquire()
        with pytest.raises(CircuitOpen): await breaker.acquire()
        await breaker.failure(probe)
        with pytest.raises(CircuitOpen): await breaker.acquire()
        now[0] = 10
        probe = await breaker.acquire(); await breaker.success(probe)
        assert await breaker.acquire() is False
    asyncio.run(run())

def test_retry_exhaustion(monkeypatch):
    monkeypatch.setattr(settings, 'backend', 'vllm')
    async def run():
        calls = []
        def handler(request):
            calls.append(request); return httpx.Response(503, text='unavailable')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(client=client)))
            with pytest.raises(HTTPException) as e: await infer(request, 'synthetic', 'summarize', 10)
            assert e.value.status_code == 502 and len(calls) == 2
    asyncio.run(run())

def test_extraction_context_overflow(monkeypatch):
    monkeypatch.setattr(settings, 'context', 520)
    monkeypatch.setattr(settings, 'max_output', 256)
    with TestClient(app) as client:
        response = client.post('/v1/extract', json={'text':'x' * 20, 'max_tokens': 128})
        assert response.status_code == 422

def test_shutdown_closes_http_client():
    with TestClient(app):
        client = app.state.client
        assert not client.is_closed
    assert client.is_closed
