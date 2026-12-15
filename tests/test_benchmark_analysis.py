"""Synthetic inputs verify arithmetic only; they are not performance measurements."""
from benchmarks.analysis import percentile, summarize

def test_synthetic_statistics():
    records = [
        {'status':'ok','elapsed_seconds':1.,'ttft_seconds':.1,'inter_event_seconds':[.2], 'usage':{'completion_tokens':4}},
        {'status':'ok','elapsed_seconds':3.,'ttft_seconds':.3,'inter_event_seconds':[.4], 'usage':{'completion_tokens':6}},
        {'status':'timeout','elapsed_seconds':4.},
    ]
    result = summarize(records, 2)
    assert result['requests_per_second'] == 1.5
    assert result['success_per_second'] == 1
    assert result['p50_seconds'] == 2
    assert result['output_tokens_per_second'] == 5
    assert abs(result['inter_event_p50_seconds'] - .3) < 1e-9
    assert percentile([], .5) is None
