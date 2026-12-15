"""Independent Transformers baseline; use only when GPU capacity permits."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--revision', default='main'); p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float16')
    p.add_argument('--batch-size', type=int, default=1); p.add_argument('--mode', choices=['sequential', 'static'], default='static')
    p.add_argument('--max-tokens', type=int, default=128); p.add_argument('--iterations', type=int, default=5)
    p.add_argument('--warmup', type=int, default=1); p.add_argument('--prompt', default='Synthetic report: two requests timed out.')
    p.add_argument('--manifest')
    p.add_argument('--output', help='write measured JSON to this path')
    return p

def run(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if min(a.batch_size, a.iterations, a.max_tokens) < 1 or a.warmup < 0: raise ValueError('invalid iteration or token count')
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if device.type == 'cuda' and a.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 unsupported')
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize(device)
    def memory():
        if device.type != 'cuda': return None
        free, total = torch.cuda.mem_get_info(device)
        return {'allocated': torch.cuda.memory_allocated(device), 'reserved': torch.cuda.memory_reserved(device), 'free': free, 'total': total}
    before = memory(); start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=getattr(torch, a.dtype)).to(device).eval()
    sync(); load = time.perf_counter() - start; after_load = memory()
    from app.main import messages
    prompt = tokenizer.apply_chat_template(messages(a.prompt, 'summarize'), tokenize=False, add_generation_prompt=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    def generate(count):
        inputs = tokenizer([prompt] * count, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
        sync(); start = time.perf_counter()
        output = model.generate(**inputs, max_new_tokens=a.max_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        sync(); elapsed = time.perf_counter()-start
        generated = output[:, inputs['input_ids'].shape[1]:]
        eos_ids = model.generation_config.eos_token_id
        if eos_ids is None: eos_ids = []
        if isinstance(eos_ids, int): eos_ids = [eos_ids]
        counts = []
        for row in generated.tolist():
            counts.append(next((i+1 for i, token in enumerate(row) if token in eos_ids), len(row)))
        return {'seconds': elapsed, 'output_tokens': sum(counts), 'requests': count}
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        sync(); warm_start=time.perf_counter()
        for _ in range(a.warmup): generate(a.batch_size if a.mode == 'static' else 1)
        warmup_seconds=time.perf_counter()-warm_start
        samples=[]
        for _ in range(a.iterations):
            if a.mode == 'static': samples.append(generate(a.batch_size))
            else:
                entries=[generate(1) for _ in range(a.batch_size)]
                samples.append({'seconds': sum(x['seconds'] for x in entries), 'output_tokens': sum(x['output_tokens'] for x in entries), 'requests': a.batch_size, 'individual_seconds': [x['seconds'] for x in entries]})
    return {'origin':'measured','model': a.model, 'revision': a.revision, 'device': str(device), 'dtype': a.dtype, 'mode': a.mode, 'batch_size': a.batch_size, 'max_tokens': a.max_tokens, 'prompt_sha256': hashlib.sha256(a.prompt.encode()).hexdigest(), 'manifest_sha256': getattr(a,'manifest_sha256',None), 'sampling': 'greedy', 'runtime_revision':'unverified', 'runtime_precision':str(next(model.parameters()).dtype), 'load_seconds': load, 'warmup_seconds': warmup_seconds, 'memory_before': before, 'memory_after_load': after_load, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None, 'samples': samples}

if __name__ == '__main__':
    args = parser().parse_args()
    if args.manifest:
        from benchmarks.workload import load
        workload,args.manifest_sha256=load(args.manifest); args.prompt=workload['prompt']; args.max_tokens=workload['max_tokens']
    result = run(args); data = json.dumps(result, indent=2)
    if args.output: Path(args.output).write_text(data + '\n', encoding='utf-8')
    else: print(data)
