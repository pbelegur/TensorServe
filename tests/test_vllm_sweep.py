from scripts.vllm_sweep import BASE, plan

def test_sweep_varies_one_engine_parameter():
    runs=plan()
    assert runs[0][1] == BASE
    assert all(sum(config[k]!=BASE[k] for k in BASE)==1 for _, config in runs[1:])
    assert len({name for name,_ in runs}) == len(runs)
