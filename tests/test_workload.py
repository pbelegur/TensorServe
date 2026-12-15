from pathlib import Path
from benchmarks.workload import load

def test_shared_workload_deterministic():
    path=Path(__file__).resolve().parents[1]/'samples'/'workload.json'
    first,digest=load(path)
    second,digest2=load(path)
    assert first==second and digest==digest2 and first['sampling']=='greedy'
