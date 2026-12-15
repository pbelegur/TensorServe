"""Resumable GPU experiment driver. No infrastructure is provisioned."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('preflight', 'build', 'cuda', 'vllm', 'pytorch', 'report')
DEPS = {'preflight': (), 'build': ('preflight',), 'cuda': ('build',), 'vllm': ('build',), 'pytorch': ('build',), 'report': ('cuda', 'vllm', 'pytorch')}
PROFILES = {'smoke': {'sizes': [128], 'levels': [1, 2], 'requests': 2}, 'standard': {'sizes': [128, 256, 512, 1024], 'levels': [1, 2, 4, 8, 16, 32, 64], 'requests': 64}, 'full': {'sizes': [128, 256, 512, 1024, 2048], 'levels': [1, 2, 4, 8, 16, 32, 64], 'requests': 256}}
CONFIG_ENV = ('DOCINFER_CONTEXT','GPU_MEMORY_UTILIZATION','MAX_NUM_SEQS','MAX_BATCHED_TOKENS','TENSOR_PARALLEL_SIZE','PREFIX_CACHE_FLAG')

class WorkflowError(Exception): pass

class Workflow:
    def __init__(self, output, profile, model, revision, dtype, timeout, dry_run=False, runner=subprocess.run):
        self.output = Path(output).resolve(); self.profile = profile; self.model = model; self.revision = revision; self.dtype = dtype
        self.timeout = timeout; self.dry_run = dry_run; self.runner = runner
        self.project = 'docinfer-exp-' + uuid.uuid4().hex[:12]
        self.env = {**os.environ, 'COMPOSE_PROJECT_NAME': self.project, 'DOCINFER_BACKEND':'vllm', 'DOCINFER_MODEL':model, 'MODEL_REVISION':revision, 'MODEL_DTYPE':{'float16':'half','bfloat16':'bfloat16','float32':'float32'}[dtype]}
        self.signature = hashlib.sha256(json.dumps([profile,model,revision,dtype,{k:self.env.get(k) for k in CONFIG_ENV}],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.state_file = self.output / 'workflow-state.json'; self.state = {'signature': self.signature, 'stages': {}}
        self.created_services = False
        if not dry_run:
            self.output.mkdir(parents=True, exist_ok=True)
            if self.state_file.exists():
                self.state = json.loads(self.state_file.read_text(encoding='utf-8'))
                if self.state.get('signature') != self.signature: raise WorkflowError('output directory belongs to a different profile or model configuration')

    def persist(self):
        if not self.dry_run:
            temporary = self.state_file.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.state, indent=2)+'\n', encoding='utf-8')
            temporary.replace(self.state_file)

    def command(self, args, stage, result=None):
        if self.dry_run:
            print(json.dumps({'stage':stage,'command':args})); return
        log = self.output / (stage+'.log')
        with log.open('a', encoding='utf-8') as f:
            f.write('$ '+json.dumps(args)+'\n'); f.flush()
            try:
                completed = self.runner(args, cwd=ROOT, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                f.write('command timed out\n'); raise WorkflowError(f'{stage} timed out') from exc
            f.write(completed.stdout or '')
            f.write(completed.stderr or '')
            if completed.returncode: raise WorkflowError(f'{stage} command exited {completed.returncode}; see {log}')
            if result is not None: (self.output / result).write_text(completed.stdout or '',encoding='utf-8')

    def compose(self, stage, *args, result=None):
        self.command(['docker','compose','--profile','gpu','--profile','observability',*args],stage,result)

    def container(self, stage, options, image, args, result=None):
        name=self.project+'-'+uuid.uuid4().hex[:8]
        try:
            self.command(['docker','run','--rm','--name',name,*options,image,*args],stage,result)
        except Exception:
            # A timed-out Docker client may leave its container alive.
            try: self.command(['docker','rm','-f',name],'cleanup')
            except Exception as cleanup_error: print('container cleanup failed: '+str(cleanup_error),file=sys.stderr)
            raise

    def start_services(self, stage):
        # Mark before launch so failed launches are cleaned up too.
        self.created_services = True
        self.compose(stage, 'up','-d','gateway','vllm','gpu-exporter','prometheus','grafana')
        self.command(['docker','compose','exec','-T','gateway','python','-c',"import time,urllib.request; end=time.monotonic()+300\nwhile True:\n try:\n  urllib.request.urlopen('http://vllm:8000/health',timeout=3); break\n except Exception:\n  if time.monotonic()>end: raise\n  time.sleep(3)"],stage)

    def run_stage(self, stage):
        p=PROFILES[self.profile]; out=str(self.output)
        if stage == 'preflight':
            self.command(['nvidia-smi','-q'],stage,'gpu.txt'); self.command(['docker','info'],stage,'docker.txt')
            self.command(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],stage,'vram.txt')
            if not self.dry_run:
                rows=(self.output/'vram.txt').read_text().splitlines()
                minimum=int(self.env.get('MIN_VRAM_MIB','14000'))
                if len(rows)!=1 or int(rows[0].strip())<minimum: raise WorkflowError(f'requires one GPU with at least {minimum} MiB VRAM')
            self.container(stage,['--gpus','all'],'nvidia/cuda:12.4.1-base-ubuntu22.04',['nvidia-smi'],'container-gpu.txt')
            if not self.dry_run: (self.output/'provenance.json').write_text(json.dumps({'origin':'measured','note':'Locally recorded workflow artifacts; not cryptographically authenticated.'})+'\n',encoding='utf-8')
        elif stage == 'build':
            self.command(['docker','build','-f','infrastructure/docker/Dockerfile.cuda','-t','docinfer-cuda:local','.'],stage)
            self.compose(stage,'build')
        elif stage == 'cuda':
            self.command(['docker','image','inspect','docinfer-cuda:local'],stage)
            for n in p['sizes']:
                self.container(stage,['--gpus','all','-v',out+':/results'],'docinfer-cuda:local',[str(n),str(n),str(n),'--json',f'/results/cuda-{n}.json','--csv',f'/results/cuda-{n}.csv'])
            self.container(stage,['--gpus','all','--entrypoint','/build/streams'],'docinfer-cuda:local',['257','131','129','32','4'],'streams.json')
        elif stage == 'vllm':
            self.start_services(stage)
            self.compose(stage,'exec','-T','vllm','python','/workspace/benchmarks/verify_runtime.py','--url','http://vllm:8000','--model',self.model,'--revision',self.revision,'--output','/tmp/docinfer-runtime.json')
            self.compose(stage,'exec','-T','vllm','cat','/tmp/docinfer-runtime.json',result='runtime-verification.json')
            for endpoint in ('summarize','extract'):
                code = "import json,os,urllib.request; h={'Content-Type':'application/json','X-API-Key':os.getenv('DOCINFER_API_KEY','')}; r=urllib.request.Request('http://localhost:8000/v1/"+endpoint+"',data=json.dumps({'text':'Synthetic report: two requests timed out.'}).encode(),headers=h); print(urllib.request.urlopen(r,timeout=120).read().decode())"
                self.compose(stage,'exec','-T','gateway','python','-c',code,result=endpoint+'.json')
            for n in p['levels']:
                self.compose(stage,'exec','-T','gateway','python','benchmarks/inference_benchmark.py','--manifest','samples/workload.json','--url','http://vllm:8000','--model',self.model,'--revision',self.revision,'--dtype',self.dtype,'--concurrency',str(n),'--requests',str(p['requests']),result=f'vllm-{n}.json')
            for endpoint in ('vllm:8000','gpu-exporter:9400'):
                self.compose(stage,'exec','-T','gateway','python','-c',f"import urllib.request; print(urllib.request.urlopen('http://{endpoint}/metrics').read().decode())",result=endpoint.split(':')[0]+'-metrics.txt')
        elif stage == 'pytorch':
            if self.created_services: self.compose(stage,'stop','vllm')
            for mode in ('sequential','static'):
                name=self.project+'-'+mode
                try:
                    self.compose(stage,'run','--rm','--name',name,'--no-deps','--entrypoint','python','vllm','/workspace/inference/pytorch_baseline/run.py','--manifest','/workspace/samples/workload.json','--model',self.model,'--revision',self.revision,'--dtype',self.dtype,'--mode',mode,'--batch-size','4',result=f'pytorch-{mode}.json')
                except Exception:
                    try: self.command(['docker','rm','-f',name],'cleanup')
                    except Exception as exc: print('container cleanup failed: '+str(exc),file=sys.stderr)
                    raise
        elif stage == 'report':
            vllm=[str(self.output/f'vllm-{n}.json') for n in p['levels']]; torch=[str(self.output/f'pytorch-{mode}.json') for mode in ('sequential','static')]
            self.command([sys.executable,'benchmarks/chart.py',*vllm,'--output',str(self.output/'throughput.svg')],stage)
            self.command([sys.executable,'benchmarks/chart.py',*vllm,'--output',str(self.output/'latency.svg'),'--metric','latency'],stage)
            self.command([sys.executable,'benchmarks/report.py',*vllm,*torch,'--output',str(self.output/'report.md'),'--cuda',*[str(self.output/f'cuda-{n}.json') for n in p['sizes']],'--streams',str(self.output/'streams.json'),'--hardware',str(self.output/'gpu.txt')],stage)
            self.command([sys.executable,'benchmarks/compare_backends.py',*vllm,*torch,'--json',str(self.output/'comparison.json'),'--csv',str(self.output/'comparison.csv')],stage)
            self.command([sys.executable,'benchmarks/comparison_chart.py',str(self.output/'comparison.json'),'--output',str(self.output/'backend-comparison.svg')],stage)
            self.command([sys.executable,'benchmarks/generate_report.py','--input',str(self.output),'--output',str(self.output)],stage)

    def execute(self, selected=None, resume=False):
        stages = [selected] if selected else list(STAGES)
        if selected and not self.dry_run:
            missing=[d for d in DEPS[selected] if not self.complete(d)]
            if missing: raise WorkflowError('missing successful prerequisite stages: '+', '.join(missing))
        try:
            for stage in stages:
                if resume and self.complete(stage): continue
                if not self.dry_run:
                    # A rerun invalidates dependent results, including prior reports.
                    invalid = {stage}
                    for downstream in STAGES:
                        if any(dep in invalid for dep in DEPS[downstream]): invalid.add(downstream)
                    for downstream in invalid - {stage}: self.state['stages'].pop(downstream,None)
                    self.state['stages'][stage]={'status':'running','started':time.time()}; self.persist()
                try: self.run_stage(stage)
                except Exception as exc:
                    if not self.dry_run: self.state['stages'][stage]={'status':'failed','error':str(exc),'finished':time.time()}; self.persist()
                    raise
                if not self.dry_run: self.state['stages'][stage]={'status':'success','finished':time.time()}; self.persist()
        finally:
            if self.created_services:
                primary_failure = sys.exc_info()[0] is not None
                try: self.compose('cleanup','down','--remove-orphans')
                except Exception as exc:
                    if not self.dry_run:
                        self.state['cleanup']={'status':'failed','error':str(exc)}; self.persist()
                    if not primary_failure: raise WorkflowError('cleanup failed: '+str(exc)) from exc
                    print('cleanup failed: '+str(exc),file=sys.stderr)

    def complete(self, stage):
        if self.state['stages'].get(stage,{}).get('status') != 'success': return False
        p=PROFILES[self.profile]
        outputs = {
            'preflight':['gpu.txt','docker.txt','vram.txt','container-gpu.txt','provenance.json'],
            'build':[],
            'cuda':['streams.json']+[f'cuda-{n}.json' for n in p['sizes']]+[f'cuda-{n}.csv' for n in p['sizes']],
            'vllm':['runtime-verification.json','summarize.json','extract.json','vllm-metrics.txt','gpu-exporter-metrics.txt']+[f'vllm-{n}.json' for n in p['levels']],
            'pytorch':['pytorch-sequential.json','pytorch-static.json'],
            'report':['throughput.svg','latency.svg','backend-comparison.svg','report.md','comparison.json','comparison.csv'],
        }
        return all((self.output/name).is_file() for name in outputs[stage])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile',choices=PROFILES,default='standard'); p.add_argument('--stage',choices=STAGES); p.add_argument('--resume',action='store_true'); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--output',default=os.getenv('OUTPUT_DIR','benchmarks/results/current')); p.add_argument('--timeout',type=float,default=1800)
    p.add_argument('--model',default=os.getenv('DOCINFER_MODEL','Qwen/Qwen2.5-0.5B-Instruct')); p.add_argument('--revision',default=os.getenv('MODEL_REVISION','main')); p.add_argument('--dtype',choices=['float16','bfloat16','float32'],default='float16')
    a=p.parse_args()
    if a.timeout<=0: p.error('timeout must be positive')
    try: Workflow(a.output,a.profile,a.model,a.revision,a.dtype,a.timeout,a.dry_run).execute(a.stage,a.resume)
    except (WorkflowError,OSError,ValueError) as exc: print(str(exc),file=sys.stderr); return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
