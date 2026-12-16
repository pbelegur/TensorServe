import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import EXTRACTION_SCHEMA, app, settings


@pytest.mark.parametrize('wire_format', ['guided_json', 'structured_outputs'])
def test_vllm_extraction_sends_schema_for_text_and_file(monkeypatch, wire_format):
    monkeypatch.setattr(settings, 'backend', 'vllm')
    monkeypatch.setattr(settings, 'structured_output', wire_format)
    seen = []
    async def post(url, *, json, **kwargs):
        if url.endswith('/tokenize'):
            return httpx.Response(200, json={'count': 10, 'max_model_len': 4096}, request=httpx.Request('POST', url))
        seen.append(json)
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"entities":[{"type":"person","value":"Ada"}]}'}}]}, request=httpx.Request('POST', url))
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.client, 'post', post)
        for path, args in [('/v1/extract', {'json': {'text': 'Ada'}}), ('/v1/extract/file', {'files': {'file': ('a.txt', b'Ada', 'text/plain')}})]:
            response = client.post(path, **args)
            assert response.status_code == 200
            assert response.json()['result']['entities'] == [{'type': 'person', 'value': 'Ada'}]
        summary = client.post('/v1/summarize', json={'text': 'Ada'})
        assert summary.status_code == 200
    assert len(seen) == 3
    for payload in seen[:2]:
        assert payload.get(wire_format) == (EXTRACTION_SCHEMA if wire_format == 'guided_json' else {'json': EXTRACTION_SCHEMA})
    assert 'guided_json' not in seen[2] and 'structured_outputs' not in seen[2]


@pytest.mark.parametrize('content', [
    'not json', '[]', '{}', '{"entities":null}', '{"entities":{}}',
    '{"entities":[{}]}', '{"entities":[{"type":"person"}]}',
    '{"entities":[{"type":42,"value":"Ada"}]}',
    '{"entities":[{"type":"person","value":null}]}',
])
def test_invalid_extraction_response_is_502(monkeypatch, content):
    monkeypatch.setattr(settings, 'backend', 'vllm')
    async def post(url, *, json, **kwargs):
        body = {'count': 10, 'max_model_len': 4096} if url.endswith('/tokenize') else {'choices': [{'message': {'content': content}}]}
        return httpx.Response(200, json=body, request=httpx.Request('POST', url))
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.client, 'post', post)
        response = client.post('/v1/extract', json={'text': 'Ada'})
        assert response.status_code == 502
        assert 'invalid JSON' in response.json()['detail']


def test_unsupported_structured_format_fails_closed(monkeypatch):
    monkeypatch.setattr(settings, 'backend', 'vllm')
    monkeypatch.setattr(settings, 'structured_output', 'unknown')
    async def post(url, *, json, **kwargs):
        assert url.endswith('/tokenize')
        return httpx.Response(200, json={'count': 10, 'max_model_len': 4096}, request=httpx.Request('POST', url))
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.client, 'post', post)
        assert client.post('/v1/extract', json={'text': 'Ada'}).status_code == 503
