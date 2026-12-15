"""Normalize independently collected benchmark artifacts; never manufacture missing metrics."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.analysis import percentile

CONFIG = ('model', 'revision', 'dtype', 'prompt_sha256', 'max_tokens', 'sampling')

def normalize(runs, require_manifest=False):
    if not runs: raise ValueError('no benchmark artifacts')
    manifests=[run.get('manifest_sha256') for run in runs]
    if require_manifest and not all(manifests): raise ValueError('workload manifest evidence required')
    if require_manifest and not ({'sequential','static'} <= {r.get('mode') for r in runs} and any('summary' in r for r in runs)):
        raise ValueError('controlled comparison requires all three backends')
    if any(manifests) and (not all(manifests) or len(set(manifests)) != 1):
        raise ValueError('missing or inconsistent manifest_sha256')
    for key in CONFIG:
        values = [run.get(key) for run in runs]
        if any(v is None or v == '' for v in values) or len(set(values)) != 1:
            raise ValueError(f'missing or inconsistent {key}')
    rows=[]
    for run in runs:
        if 'summary' in run:
            s=run['summary']; records=run['requests']
            tpot=[(r['elapsed_seconds']-r['ttft_seconds'])/(r['usage']['completion_tokens']-1) for r in records if r.get('status')=='ok' and r.get('ttft_seconds') is not None and r.get('usage') and r['usage'].get('completion_tokens',0)>1]
            rows.append({'backend':'vllm', 'concurrency':run['concurrency'], 'requests_per_second':s['success_per_second'], 'output_tokens_per_second':s['output_tokens_per_second'], 'p50_seconds':s['p50_seconds'], 'p95_seconds':s['p95_seconds'], 'p99_seconds':s['p99_seconds'], 'ttft_p50_seconds':s['ttft_p50_seconds'], 'tpot_p50_seconds':percentile(tpot,.5), 'gpu_memory_bytes':None, 'gpu_utilization_ratio':None})
        else:
            samples=run['samples']; total=sum(s['seconds'] for s in samples)
            if total <= 0: raise ValueError('non-positive duration')
            lat=[]
            for sample in samples:
                if run['mode']=='sequential': lat.extend(sample.get('individual_seconds', []))
                else: lat.extend([sample['seconds']]*sample['requests'])
            rows.append({'backend':'pytorch_'+run['mode'], 'concurrency':1 if run['mode']=='sequential' else run['batch_size'], 'requests_per_second':sum(s['requests'] for s in samples)/total, 'output_tokens_per_second':sum(s['output_tokens'] for s in samples)/total, 'p50_seconds':percentile(lat,.5), 'p95_seconds':percentile(lat,.95), 'p99_seconds':percentile(lat,.99), 'ttft_p50_seconds':None, 'tpot_p50_seconds':None, 'gpu_memory_bytes':run.get('peak_allocated_bytes'), 'gpu_utilization_ratio':None})
    return {'configuration':{**{k:runs[0][k] for k in CONFIG},'manifest_sha256':manifests[0]}, 'runtime_evidence':{'vllm_revision':'unverified','vllm_precision':'unverified'}, 'warning':'vLLM revision and precision are not verified. Workload arrival patterns and memory metrics differ; PyTorch static batch latency represents batch duration.', 'rows':rows}

def main():
    p=argparse.ArgumentParser(); p.add_argument('inputs', nargs='+'); p.add_argument('--json',required=True); p.add_argument('--csv',required=True); p.add_argument('--allow-legacy',action='store_true')
    a=p.parse_args(); result=normalize([json.loads(Path(x).read_text(encoding='utf-8')) for x in a.inputs],require_manifest=not a.allow_legacy)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    with open(a.csv,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result['rows'][0])); writer.writeheader(); writer.writerows(result['rows'])

if __name__=='__main__': main()
