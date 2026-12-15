from types import SimpleNamespace
import scripts.upstream_timeout as experiment

def test_simulated_upstream_fault_restores(monkeypatch):
    calls=[]; written=[]
    def command(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout='synthetic-image\n' if 'images' in args else '{"delayed_requests":1}' if 'exec' in args else '')
    class Client:
        def __init__(self,**kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get(self,url): return SimpleNamespace(status_code=200,text='synthetic metrics')
        def post(self,*args,**kwargs): return SimpleNamespace(status_code=504)
    monkeypatch.setattr(experiment.subprocess,'run',command)
    monkeypatch.setattr(experiment.httpx,'Client',Client)
    monkeypatch.setattr(experiment.Path,'write_text',lambda self,data,**kwargs: written.append(data))
    args=SimpleNamespace(project='docinfer-exp-fixture',delay=2,timeout=1,ready_timeout=2,url='http://synthetic',output='ignored.json')
    experiment.run(args)
    assert any(cmd[:3]==['docker','rm','-f'] for cmd in calls)
    assert sum('gateway' in cmd and 'up' in cmd for cmd in calls)==2
    assert '"passed": true' in written[0]
