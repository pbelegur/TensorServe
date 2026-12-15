from benchmarks.chart import make_chart
from benchmarks.report import render
from benchmarks.comparison_chart import render as comparison_chart

def test_chart_synthetic_label():
    chart = make_chart([(1,2),(2,3)], 'SYNTHETIC DATA')
    assert 'SYNTHETIC DATA' in chart and '<polyline' in chart

def test_report_synthetic():
    run = {'concurrency': 2, 'summary': {'success_per_second': 3, 'output_tokens_per_second': None, 'p95_seconds': .4}}
    report = render([run], synthetic=True)
    assert 'SYNTHETIC TEST INPUTS' in report and '| vLLM | 2 | 3.000 | unavailable | 0.400 |' in report

def test_comparison_chart_synthetic():
    chart=comparison_chart([{'backend':'vllm','concurrency':2,'requests_per_second':3}])
    assert 'vllm: 3.000' in chart and 'not equivalent' in chart
