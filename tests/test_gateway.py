import asyncio
import io
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import Admission, app, chunks

@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client

def test_end_to_end(client):
    r = client.post('/v1/summarize', json={'text': 'Synthetic report: service availability was high.'})
    assert r.status_code == 200
    assert r.json()['backend'] == 'mock'
    assert r.json()['result'].startswith('[MOCK]')
    assert r.headers['x-request-id'] == r.json()['request_id']

def test_extract_and_batch(client):
    r = client.post('/v1/extract', json={'text': 'Synthetic test'})
    assert r.status_code == 200 and r.json()['result']['entities'] == []
    r = client.post('/v1/summarize/batch', json={'documents': [{'text': 'one'}, {'text': 'two'}]})
    assert r.status_code == 200 and len(r.json()) == 2

def test_validation_and_file(client):
    assert client.post('/v1/summarize', json={'text': ''}).status_code == 422
    assert client.post('/v1/summarize/file', files={'file': ('a.txt', b'hello', 'text/plain')}).status_code == 200
    assert client.post('/v1/summarize/file', files={'file': ('a.pdf', b'bad', 'application/pdf')}).status_code == 422
    assert client.get('/ready').status_code == 200
    assert 'docinfer_requests_total' in client.get('/metrics').text

def test_chunks_preserve_unicode():
    value = 'aé🙂' * 12
    parts = chunks(value, 8)
    assert ''.join(parts) == value
    assert all(len(part.encode()) <= 8 for part in parts)

def test_bounded_admission():
    async def run():
        admission = Admission(1, 0)
        async with admission.enter():
            with pytest.raises(Exception) as exc:
                async with admission.enter(): pass
            assert exc.value.status_code == 429
        assert admission.admitted == 0
    asyncio.run(run())

def test_pdf_extraction(client):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject(); stream.set_data(b'BT /F1 12 Tf 10 100 Td (Synthetic PDF report) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    data = io.BytesIO(); writer.write(data)
    r = client.post('/v1/summarize/file', files={'file': ('sample.pdf', data.getvalue(), 'application/pdf')})
    assert r.status_code == 200, r.text
    assert 'Synthetic PDF report' in r.json()['result']
    assert client.post('/v1/summarize/file', files={'file': ('bad.pdf', b'%PDF-invalid', 'application/pdf')}).status_code == 422

def test_server_tokenization_chunks(monkeypatch):
    from app.main import model_chunks, settings
    monkeypatch.setattr(settings, 'backend', 'vllm')
    monkeypatch.setattr(settings, 'context', 20)
    seen = []
    def handler(req):
        import json
        payload = json.loads(req.content)
        assert req.url.path == '/tokenize'
        text = payload['messages'][1]['content']
        seen.append(text)
        return httpx.Response(200, json={'count': len(text) + 4, 'max_model_len': 20, 'tokens': []})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(client=client)))
            parts = await model_chunks(request, 'abcdefghijklmnopqrstuvwxyz', 'summarize', 4)
            assert ''.join(parts) == 'abcdefghijklmnopqrstuvwxyz'
            assert all(len(p) + 4 + 4 <= 20 for p in parts)
    asyncio.run(run())

def test_dashboard_queue_and_file_extraction(client):
    assert 'Document inference console' in client.get('/').text
    queue = client.get('/v1/queue').json()
    assert queue['active'] == queue['waiting'] == 0
    assert queue['capacity'] >= queue['concurrency_limit']
    response = client.post('/v1/extract/file', files={'file': ('sample.txt', b'synthetic', 'text/plain')})
    assert response.status_code == 200
    assert response.json()['backend'] == 'mock'
    assert response.json()['result']['note'] == 'mock backend'
