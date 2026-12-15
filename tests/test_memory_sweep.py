from benchmarks.memory_sweep import metrics

def test_metrics_synthetic_fixture():
    data='''# synthetic metrics only
vllm:gpu_cache_usage_perc{model_name="demo"} 0.25
docinfer_gpu_memory_used_bytes{gpu="0"} 1234
unrelated 77
'''
    assert metrics(data)=={'vllm:gpu_cache_usage_perc':[.25], 'docinfer_gpu_memory_used_bytes':[1234.]}
