import json
import uuid
from pathlib import Path
import pytest
from benchmarks.generate_report import generate

@pytest.fixture
def reportdir():
    path=Path(__file__).parent/('.report-test-'+uuid.uuid4().hex); path.mkdir()
    yield path
    for item in path.iterdir():
        if item.is_dir():
            for file in item.iterdir(): file.unlink()
            item.rmdir()
        else: item.unlink()
    path.rmdir()

def test_missing_and_synthetic_are_not_reported_as_real(reportdir):
    with pytest.raises(FileNotFoundError): generate(reportdir,reportdir/'out')
    (reportdir/'provenance.json').write_text('{"origin":"synthetic"}',encoding='utf-8')
    with pytest.raises(ValueError,match='synthetic'): generate(reportdir,reportdir/'out')
    text=generate(reportdir,reportdir/'out',allow_synthetic=True)
    assert 'SYNTHETIC TEST INPUTS' in text and 'Pending:' in text

def test_invalid_or_mismatched_artifact_rejected(reportdir):
    (reportdir/'provenance.json').write_text('{"origin":"measured"}',encoding='utf-8')
    (reportdir/'gpu.txt').write_text('recorded GPU metadata',encoding='utf-8')
    (reportdir/'cuda-128.json').write_text(json.dumps({'origin':'synthetic','samples':[{'max_abs_error':0}]}),encoding='utf-8')
    with pytest.raises(ValueError,match='origin'): generate(reportdir,reportdir/'out')
    (reportdir/'cuda-128.json').write_text('{invalid',encoding='utf-8')
    with pytest.raises(ValueError): generate(reportdir,reportdir/'out')

def test_incompatible_synthetic_runs_rejected(reportdir):
    (reportdir/'provenance.json').write_text('{"origin":"synthetic"}',encoding='utf-8')
    config={'origin':'synthetic','model':'a','revision':'r','dtype':'float16','prompt_sha256':'p','manifest_sha256':'m','max_tokens':10,'sampling':'greedy'}
    vllm={**config,'concurrency':1,'summary':{'success_per_second':1,'output_tokens_per_second':1,'p95_seconds':1},'requests':[]}
    sample={'seconds':1,'requests':1,'output_tokens':1,'individual_seconds':[1]}
    for name,data in [('vllm-1.json',vllm),('pytorch-static.json',{**config,'mode':'static','batch_size':1,'samples':[sample]}),('pytorch-sequential.json',{**config,'model':'different','mode':'sequential','batch_size':1,'samples':[sample]})]:
        (reportdir/name).write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError,match='model'): generate(reportdir,reportdir/'out',allow_synthetic=True)
