import httpx

from benchmarks.evaluate_extraction import evaluate, score
from app.main import messages


def test_pair_scoring_counts_wrong_values_and_duplicates():
    expected = [{'type': 'Priority', 'value': 'High'}, {'type': 'Owner', 'value': 'Ana'},
                {'type': 'Owner', 'value': 'Ana'}]
    actual = [{'type': 'Priority', 'value': 'Priority'}, {'type': 'Owner', 'value': 'Ana'}]
    result = score(expected, actual)
    assert (result['matched'], result['expected'], result['predicted']) == (1, 3, 2)
    assert result['missing'] == [{'type': 'Owner', 'value': 'Ana'}, {'type': 'Priority', 'value': 'High'}]
    assert result['extra'] == [{'type': 'Priority', 'value': 'Priority'}]
    assert not result['exact']


def test_evaluation_reports_failures_and_rejects_mock():
    cases = [
        {'id': 'correct', 'text': 'Service: Payments', 'expected': [{'type': 'Service', 'value': 'Payments'}]},
        {'id': 'mock', 'text': 'Priority: P1', 'expected': [{'type': 'Priority', 'value': 'P1'}]},
        {'id': 'failed', 'text': 'Owner: Ada', 'expected': [{'type': 'Owner', 'value': 'Ada'}]},
    ]
    def handler(req):
        import json
        text = json.loads(req.content)['text']
        if text.startswith('Owner'):
            return httpx.Response(502, json={'detail': 'failed'})
        return httpx.Response(200, json={'backend': 'mock' if text.startswith('Priority') else 'vllm',
                                         'model': 'test', 'result': {'entities': [{'type': 'Service', 'value': 'Payments'}]}})
    with httpx.Client(base_url='http://test', transport=httpx.MockTransport(handler)) as client:
        report = evaluate(cases, client, 256)
    summary = report['summary']
    assert (summary['successful_requests'], summary['failed_requests'], summary['exact_documents']) == (1, 2, 1)
    assert summary['precision_on_successes'] == 1
    assert summary['recall_all_documents'] == 1 / 3


def test_prompt_separates_document_and_requires_exact_values():
    prompt = messages('Priority: P1', 'extract')
    assert 'field name as its value' in prompt[0]['content']
    assert 'preserving case' in prompt[0]['content']
    assert prompt[1] == {'role': 'user', 'content': 'Priority: P1'}
