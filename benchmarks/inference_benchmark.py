"""Direct streaming vLLM benchmark: first content event and inter-event timing."""
import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.analysis import summarize
from benchmarks.workload import load as load_workload
from app.main import messages

async def run(args):
    # Open-loop overload schedules arrivals independently of completion; request
    # count bounds total in-flight tasks. Other patterns use the concurrency cap.
    sem = asyncio.Semaphore(args.requests if args.pattern == 'overload' else args.concurrency)
    records = []
    limits = httpx.Limits(max_connections=max(args.requests, args.concurrency) if args.pattern == 'overload' else args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        async def one(index):
            if args.pattern == 'overload':
                await asyncio.sleep(index / args.rate)
            elif args.pattern == 'burst':
                await asyncio.sleep((index // args.concurrency) * args.burst_interval)
            async with sem:
                started = time.perf_counter(); first = None; last = None; gaps = []; chunks = 0
                try:
                    payload = {'model': args.model, 'messages': messages(args.prompt, 'summarize'), 'temperature': 0, 'max_tokens': args.max_tokens, 'stream': True, 'stream_options': {'include_usage': True}}
                    async with client.stream('POST', args.url.rstrip('/') + '/v1/chat/completions', json=payload) as response:
                        response.raise_for_status()
                        usage = None
                        async for line in response.aiter_lines():
                            if not line.startswith('data:'): continue
                            data = line[5:].strip()
                            if data == '[DONE]': break
                            event = json.loads(data)
                            if event.get('usage'): usage = event['usage']
                            choices = event.get('choices') or []
                            if choices and choices[0].get('delta', {}).get('content'):
                                now = time.perf_counter(); chunks += 1
                                if first is None: first = now - started
                                if last is not None: gaps.append(now - last)
                                last = now
                    records.append({'index': index, 'status': 'ok', 'elapsed_seconds': time.perf_counter()-started, 'ttft_seconds': first, 'inter_event_seconds': gaps, 'content_events': chunks, 'usage': usage})
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    records.append({'index': index, 'status': type(exc).__name__, 'elapsed_seconds': time.perf_counter()-started})
        start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(args.requests)))
        elapsed = time.perf_counter() - start
    print(json.dumps({'origin':'measured','model': args.model, 'revision': args.revision, 'dtype': args.dtype, 'prompt_sha256': hashlib.sha256(args.prompt.encode()).hexdigest(), 'manifest_sha256': getattr(args,'manifest_sha256',None), 'max_tokens': args.max_tokens, 'sampling': 'greedy', 'metadata_source': 'operator-declared; verify against engine configuration', 'runtime_revision': 'unverified', 'runtime_precision': 'unverified', 'elapsed_seconds': elapsed, 'pattern': args.pattern, 'concurrency': args.concurrency, 'summary': summarize(records, elapsed), 'requests': records}, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8001'); p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--revision', default='main'); p.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float16')
    p.add_argument('--requests', type=int, default=10); p.add_argument('--concurrency', type=int, default=2)
    p.add_argument('--timeout', type=float, default=120); p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--prompt', default='Synthetic report: two requests timed out.')
    p.add_argument('--manifest')
    p.add_argument('--pattern', choices=['steady', 'burst', 'overload'], default='steady')
    p.add_argument('--rate', type=float, default=10, help='offered requests per second for overload')
    p.add_argument('--burst-interval', type=float, default=1)
    a = p.parse_args()
    if a.manifest:
        workload,a.manifest_sha256=load_workload(a.manifest); a.prompt=workload['prompt']; a.max_tokens=workload['max_tokens']
    if min(a.requests, a.concurrency, a.max_tokens, a.rate) <= 0 or a.burst_interval < 0 or a.requests > 10000: p.error('invalid count, rate or interval; at most 10000 requests')
    asyncio.run(run(a))
