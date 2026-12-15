"""Simple reproducible closed-loop gateway load test; output is measured, never simulated."""
import argparse
import asyncio
import json
import random
import statistics
import time
import httpx

async def run(a):
    random.seed(a.seed)
    inputs = ['Synthetic engineering report. ' * random.randint(1, a.words) for _ in range(a.requests)]
    semaphore = asyncio.Semaphore(a.concurrency)
    results = []
    async with httpx.AsyncClient(timeout=a.timeout) as client:
        async def one(text):
            async with semaphore:
                start = time.perf_counter()
                try:
                    r = await client.post(a.url + '/v1/' + a.workload, json={'text': text, 'max_tokens': a.max_tokens}, headers={'X-API-Key': a.api_key})
                    status = r.status_code
                except httpx.TimeoutException: status = 'timeout'
                except httpx.HTTPError: status = 'transport_error'
                results.append({'status': status, 'seconds': time.perf_counter() - start})
        start = time.perf_counter()
        await asyncio.gather(*(one(s) for s in inputs))
        elapsed = time.perf_counter() - start
    successful = sorted(x['seconds'] for x in results if x['status'] == 200)
    def percentile(p):
        return successful[min(len(successful)-1, int((len(successful)-1)*p))] if successful else None
    print(json.dumps({'elapsed_seconds': elapsed, 'requests_per_second': len(results)/elapsed, 'success_per_second': len(successful)/elapsed, 'p50_seconds': percentile(.5), 'p95_seconds': percentile(.95), 'p99_seconds': percentile(.99), 'results': results}, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8000'); p.add_argument('--requests', type=int, default=20)
    p.add_argument('--concurrency', type=int, default=4); p.add_argument('--words', type=int, default=20)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--max-tokens', type=int, default=128); p.add_argument('--api-key', default='')
    p.add_argument('--workload', choices=['summarize', 'extract'], default='summarize')
    args = p.parse_args()
    if min(args.requests, args.concurrency, args.words) < 1: p.error('counts must be positive')
    asyncio.run(run(args))
