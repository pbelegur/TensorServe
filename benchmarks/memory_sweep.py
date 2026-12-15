"""Run vLLM requests and capture exporter metrics; engine settings must be set at startup."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
import httpx

METRIC = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$')
WANTED = {'vllm:gpu_cache_usage_perc', 'docinfer_gpu_memory_used_bytes', 'docinfer_gpu_memory_total_bytes', 'docinfer_gpu_utilization_ratio'}

def metrics(text):
    result={}
    for line in text.splitlines():
        match=METRIC.match(line.strip())
        if match and match.group(1) in WANTED:
            result.setdefault(match.group(1), []).append(float(match.group(2)))
    return result

def snapshot(client, engine, gpu):
    result={}
    for name,url in [('vllm',engine.rstrip('/')+'/metrics'),('gpu',gpu.rstrip('/')+'/metrics')]:
        response=client.get(url); response.raise_for_status(); result[name]=metrics(response.text)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--vllm-url',default='http://vllm:8000'); p.add_argument('--gpu-url',default='http://gpu-exporter:9400')
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--revision',required=True)
    p.add_argument('--dtype',choices=['float16','bfloat16','float32'],default='float16')
    p.add_argument('--concurrency',type=int,default=2); p.add_argument('--input-repetitions',type=int,default=20)
    p.add_argument('--output-tokens',type=int,default=64); p.add_argument('--requests',type=int,default=4)
    p.add_argument('--engine-config',required=True,help='JSON describing actual engine configuration, recorded as supplied')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if min(a.concurrency,a.input_repetitions,a.output_tokens,a.requests)<1: p.error('counts must be positive')
    config=json.loads(a.engine_config)
    with httpx.Client(timeout=10) as client:
        before=snapshot(client,a.vllm_url,a.gpu_url)
        cmd=[sys.executable,str(Path(__file__).with_name('inference_benchmark.py')),'--url',a.vllm_url,'--model',a.model,'--revision',a.revision,'--dtype',a.dtype,'--concurrency',str(a.concurrency),'--requests',str(a.requests),'--max-tokens',str(a.output_tokens),'--prompt','Synthetic text. '*a.input_repetitions]
        run=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=1800)
        after=snapshot(client,a.vllm_url,a.gpu_url)
    data={'engine_config_declared':config,'input_repetitions':a.input_repetitions,'before':before,'benchmark':json.loads(run.stdout),'after':after,'note':'Snapshots may miss transient peaks; VRAM allocation is not KV block occupancy. Empty metric lists mean unavailable.'}
    rendered=json.dumps(data,indent=2)+'\n'
    if a.output=='-': print(rendered,end='')
    else: Path(a.output).write_text(rendered,encoding='utf-8')

if __name__=='__main__': main()
