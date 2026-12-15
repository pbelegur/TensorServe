import pytest
from benchmarks.compare_backends import normalize

def test_synthetic_comparison():
    config={'model':'synthetic','revision':'abc','dtype':'float16','prompt_sha256':'123','max_tokens':10,'sampling':'greedy'}
    run={**config,'mode':'sequential','batch_size':2,'samples':[{'seconds':3.,'requests':2,'output_tokens':6,'individual_seconds':[1.,2.]}]}
    out=normalize([run]); row=out['rows'][0]
    assert row['requests_per_second']==pytest.approx(2/3)
    assert row['p50_seconds']==1.5 and row['ttft_p50_seconds'] is None
    with pytest.raises(ValueError, match='revision'): normalize([run,{**run,'revision':'different'}])

def test_synthetic_workload_mismatch():
    config={'model':'synthetic','revision':'abc','dtype':'float16','prompt_sha256':'123','max_tokens':10,'sampling':'greedy','mode':'static','batch_size':1,'samples':[{'seconds':1,'requests':1,'output_tokens':1}]}
    with pytest.raises(ValueError,match='manifest'): normalize([{**config,'manifest_sha256':'a'},{**config,'manifest_sha256':'b'}])
    with pytest.raises(ValueError,match='manifest'): normalize([config],require_manifest=True)
