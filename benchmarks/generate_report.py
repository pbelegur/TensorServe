"""Generate a report from an explicitly identified experiment artifact directory."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.chart import make_chart
from benchmarks.compare_backends import normalize
from benchmarks.memory_sweep import metrics
from benchmarks.report import render

def read_json(path):
    data=json.loads(path.read_text(encoding='utf-8'),parse_constant=lambda value: (_ for _ in ()).throw(ValueError('non-finite JSON')))
    if not isinstance(data,dict): raise ValueError(f'{path.name}: expected object')
    return data

def generate(directory, output, allow_synthetic=False):
    directory=Path(directory); output=Path(output)
    provenance=read_json(directory/'provenance.json')
    origin=provenance.get('origin')
    if origin not in ('measured','synthetic'): raise ValueError('unknown measurement origin')
    if origin=='synthetic' and not allow_synthetic: raise ValueError('synthetic data require --allow-synthetic')
    synthetic=origin=='synthetic'
    hardware=directory/'gpu.txt'; software=directory/'docker.txt'
    if not synthetic and (not hardware.is_file() or not hardware.read_text(encoding='utf-8').strip()): raise ValueError('measured report requires recorded hardware evidence')
    paths=sorted(directory.glob('vllm-[0-9]*.json'))+sorted(directory.glob('pytorch-*.json'))
    runs=[read_json(path) for path in paths]
    for run in runs:
        if run.get('origin')!=origin: raise ValueError('missing or mismatched artifact origin')
    have_vllm=any('summary' in run for run in runs)
    modes={r.get('mode') for r in runs}
    complete=have_vllm and {'sequential','static'}<=modes
    comparison=normalize(runs,require_manifest=True) if complete else None
    cuda=[read_json(p) for p in sorted(directory.glob('cuda-[0-9]*.json'))]
    for run in cuda:
        if run.get('origin')!=origin: raise ValueError('missing or mismatched CUDA artifact origin')
        if not run.get('samples') or not all(math.isfinite(s['max_abs_error']) and s['max_abs_error']>=0 for s in run['samples']): raise ValueError('invalid CUDA correctness samples')
    streams_path=directory/'streams.json'; streams=read_json(streams_path) if streams_path.exists() else None
    if streams and streams.get('origin')!=origin: raise ValueError('missing or mismatched stream artifact origin')
    fault_paths=sorted(directory.glob('fault-*.json')); faults=[read_json(p) for p in fault_paths]
    if any(f.get('origin')!=origin for f in faults): raise ValueError('missing or mismatched fault artifact origin')
    text=render(runs,synthetic,cuda,streams,hardware.read_text(encoding='utf-8') if hardware.exists() else None)
    text+='\n## Software specifications\n\n'+('```\n'+software.read_text(encoding='utf-8').strip()+'\n```' if software.exists() else 'Pending: software specifications not supplied.')+'\n'
    text+='\n## Correctness and comparisons\n\n'
    text+=('CUDA artifacts include CPU-reference error samples; inspect tolerances and sanitizer results separately.\n' if cuda else 'Pending: CUDA correctness and CPU/GPU, naive/tiled, pinned/pageable measurements.\n')
    if not streams: text+='Pending: stream timing and overlap trace.\n'
    if not comparison: text+='Pending: compatible PyTorch and vLLM comparison.\n'
    text+='\n## GPU and KV cache metrics\n\n'
    metric_files=[directory/'vllm-metrics.txt',directory/'gpu-exporter-metrics.txt']
    any_metrics=False
    for path in metric_files:
        if path.exists():
            parsed=metrics(path.read_text(encoding='utf-8'))
            if parsed: any_metrics=True; text+='`'+path.name+'`: `'+json.dumps(parsed,sort_keys=True)+'`\n\n'
    if not any_metrics: text+='Pending: GPU utilization, memory and KV cache metrics.\n'
    text+='\nVRAM allocation and KV block occupancy are distinct. Snapshots may miss transient peaks.\n'
    text+='\n## Reliability\n\n'
    text+=('\n'.join(f"- {f.get('scenario','unknown')}: {'passed' if f.get('passed') is True else 'failed or unverified'}" for f in faults)+'\n' if faults else 'Pending: live fault experiment results.\n')
    text+='\n## Limitations\n\nRuntime revision and precision are not verified by the standard vLLM API. GPU data require real hardware validation; client cancellation does not prove engine cancellation.\n'
    output.mkdir(parents=True,exist_ok=True)
    (output/'report.md').write_text(text,encoding='utf-8')
    points=[r for r in runs if 'summary' in r]
    for key,name,axis in [('success_per_second','throughput.svg','successful requests/s'),('p95_seconds','latency.svg','p95 seconds')]:
        values=[(r['concurrency'],r['summary'][key]) for r in points if r['summary'].get(key) is not None]
        if values: (output/name).write_text(make_chart(values,'SYNTHETIC DATA' if synthetic else 'Recorded vLLM '+key,axis),encoding='utf-8')
    if comparison: (output/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    return text

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-synthetic',action='store_true');a=p.parse_args()
    generate(a.input,a.output,a.allow_synthetic)
