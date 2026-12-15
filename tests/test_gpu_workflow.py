import json
import uuid
from pathlib import Path
import pytest
from scripts.gpu_workflow import Workflow, WorkflowError, STAGES

@pytest.fixture
def workdir():
    path = Path(__file__).parent / ('.workflow-test-' + uuid.uuid4().hex)
    path.mkdir()
    yield path
    for file in path.iterdir():
        if file.is_file(): file.unlink()
    path.rmdir()

def workflow(path, **kwargs):
    return Workflow(path,'smoke','model','revision','float16',5,**kwargs)

def test_dry_run_needs_no_gpu_or_state(workdir,capsys):
    w=workflow(workdir/'out',dry_run=True)
    w.execute()
    text=capsys.readouterr().out
    assert 'nvidia-smi' in text and 'docinfer-cuda:local' in text
    assert not (workdir/'out').exists()

def test_order_failure_resume_and_cleanup(workdir,monkeypatch):
    calls=[]; w=workflow(workdir)
    def first(stage):
        calls.append(stage)
        if stage=='vllm': w.created_services=True; raise WorkflowError('synthetic failure')
    monkeypatch.setattr(w,'run_stage',first)
    monkeypatch.setattr(w,'compose',lambda stage,*args,**kwargs: calls.append(stage))
    with pytest.raises(WorkflowError): w.execute()
    assert calls==['preflight','build','cuda','vllm','cleanup']
    state=json.loads((workdir/'workflow-state.json').read_text())
    assert state['stages']['vllm']['status']=='failed'
    calls=[]; resumed=workflow(workdir)
    monkeypatch.setattr(resumed,'run_stage',lambda stage: calls.append(stage))
    monkeypatch.setattr(resumed,'complete',lambda stage: resumed.state['stages'].get(stage,{}).get('status')=='success')
    resumed.execute(resume=True)
    assert calls==['vllm','pytorch','report']

def test_dependency_and_config_checks(workdir,monkeypatch):
    w=workflow(workdir)
    with pytest.raises(WorkflowError,match='prerequisite'): w.execute(selected='cuda')
    monkeypatch.setattr(w,'run_stage',lambda stage: None)
    w.execute(selected='preflight')
    with pytest.raises(WorkflowError,match='different profile'):
        Workflow(workdir,'full','model','revision','float16',5)

def test_mocked_commands_and_cleanup_failure(workdir):
    from subprocess import CompletedProcess
    calls=[]
    def runner(args, **kwargs):
        calls.append(args)
        return CompletedProcess(args, 1 if 'down' in args else 0, stdout='24576\n' if '--query-gpu=memory.total' in args else 'synthetic output')
    w=workflow(workdir,runner=runner)
    w.command(['nvidia-smi'],'preflight')
    assert calls[0]==['nvidia-smi']
    w.created_services=True
    with pytest.raises(WorkflowError,match='cleanup failed'): w.execute(selected='preflight')
    assert calls[-1][-2:]==['down','--remove-orphans']

def test_timeout_stops_named_container(workdir):
    from subprocess import CompletedProcess, TimeoutExpired
    calls=[]
    def runner(args, **kwargs):
        calls.append(args)
        if args[:2]==['docker','run']: raise TimeoutExpired(args, 1)
        return CompletedProcess(args, 0, stdout='', stderr='')
    w=workflow(workdir,runner=runner)
    with pytest.raises(WorkflowError,match='timed out'):
        w.container('cuda',['--gpus','all'],'docinfer-cuda:local',['128'])
    assert calls[-1][:3]==['docker','rm','-f']
