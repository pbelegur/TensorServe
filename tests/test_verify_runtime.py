import httpx
import pytest
from benchmarks.verify_runtime import verify

class Tokenizer:
    def apply_chat_template(self, *args, **kwargs): return [11,22]

def test_runtime_evidence_and_mismatch():
    def handler(request):
        return httpx.Response(200,json={'data':[{'id':'synthetic'}]} if request.url.path=='/v1/models' else {'tokens':[11,22]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result=verify(client,'http://test','synthetic',Tokenizer())
        assert result['tokenizer']=='sample_match_only' and result['precision']=='unverified_by_standard_api'
        with pytest.raises(ValueError,match='not served'): verify(client,'http://test','other',Tokenizer())
