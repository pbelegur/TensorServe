"""Create a concise report exclusively from supplied benchmark JSON files."""
import argparse
import json
import statistics
from pathlib import Path

def render(runs, synthetic=False, cuda_runs=None, streams=None, hardware=None, faults=None):
    lines = ['# DocInfer benchmark report', '', 'Data: ' + ('SYNTHETIC TEST INPUTS' if synthetic else 'measurements supplied by the operator'), '', 'These results require review of model revision, hardware, precision, workload, warmup, and system state before comparing backends.', '', '| Backend | Mode or concurrency | Requests/s | Output tokens/s | p95 seconds |', '|---|---:|---:|---:|---:|']
    def fmt(value): return 'unavailable' if value is None else f'{value:.3f}'
    for run in runs:
        if 'summary' in run:
            s=run['summary']; lines.append(f"| vLLM | {run['concurrency']} | {fmt(s['success_per_second'])} | {fmt(s['output_tokens_per_second'])} | {fmt(s['p95_seconds'])} |")
        elif run.get('samples') and 'mode' in run:
            samples=run['samples']; elapsed=sum(s['seconds'] for s in samples)
            if elapsed <= 0: raise ValueError('baseline duration must be positive')
            lines.append(f"| PyTorch {run['mode']} | {run['batch_size']} | {fmt(sum(s['requests'] for s in samples)/elapsed)} | {fmt(sum(s['output_tokens'] for s in samples)/elapsed)} | unavailable |")
    lines += ['', 'Streaming TTFT and inter-event samples are in the raw vLLM JSON; inter-event latency is not necessarily inter-token latency. GPU metrics and CUDA raw samples require separate inspection. The baseline figures exclude tokenization and compare different arrival patterns, so they are not a controlled apples-to-apples comparison.', '']
    if hardware:
        lines += ['## Recorded hardware', '', '```', hardware.strip(), '```', '']
    if cuda_runs:
        lines += ['## CUDA matrix multiplication', '', '| Shape M×N×K | Method | Host memory | CPU ms | Median kernel ms | Median H2D ms | Median D2H ms | Median end-to-end ms |', '|---|---|---|---:|---:|---:|---:|---:|']
        for run in cuda_runs:
            groups={}
            for sample in run['samples']: groups.setdefault((sample['method'],sample['memory']),[]).append(sample)
            for (method,memory), samples in groups.items():
                med=lambda k: statistics.median(s[k] for s in samples)
                lines.append(f"| {run['m']}×{run['n']}×{run['k']} | {method} | {memory} | {run['cpu_ms']:.3f} | {med('kernel_ms'):.3f} | {med('h2d_ms'):.3f} | {med('d2h_ms'):.3f} | {med('end_to_end_ms'):.3f} |")
        lines += ['', 'CPU reference and GPU kernel timing measure different execution paths; transfer and end-to-end samples are reported separately.', '']
    if streams:
        lines += ['## Stream experiment', '', f"Single stream: {streams['single_stream_ms']:.3f} ms; {streams['streams']} streams: {streams['multi_stream_ms']:.3f} ms. These are single measured runs after warmup, not proof of overlap; inspect an Nsight timeline.", '']
    if faults:
        lines += ['## Reliability experiment', '', f"Scenario: {faults['scenario']}; successes: {faults['successes']}; failures: {faults['failures']}; recovery seconds: {faults.get('recovery_seconds')}. Inspect raw readiness transitions for context.", '']
    return '\n'.join(lines)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('inputs', nargs='+'); p.add_argument('--output', required=True); p.add_argument('--synthetic', action='store_true'); p.add_argument('--cuda', nargs='*', default=[]); p.add_argument('--streams'); p.add_argument('--hardware'); p.add_argument('--fault')
    a=p.parse_args(); runs=[json.loads(Path(f).read_text(encoding='utf-8')) for f in a.inputs]
    read=lambda f:json.loads(Path(f).read_text(encoding='utf-8'))
    Path(a.output).write_text(render(runs, a.synthetic, [read(f) for f in a.cuda], read(a.streams) if a.streams else None, Path(a.hardware).read_text(encoding='utf-8') if a.hardware else None, read(a.fault) if a.fault else None), encoding='utf-8')
