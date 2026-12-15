"""Statistics shared by streaming benchmark and synthetic unit tests."""
import math

def percentile(values, p):
    values = sorted(values)
    if not values: return None
    if not 0 <= p <= 1: raise ValueError('percentile must be in [0, 1]')
    position = (len(values)-1)*p
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi]-values[lo])*(position-lo)

def summarize(records, elapsed):
    if elapsed <= 0: raise ValueError('elapsed must be positive')
    ok = [r for r in records if r['status'] == 'ok']
    lat = [r['elapsed_seconds'] for r in ok]
    first = [r['ttft_seconds'] for r in ok if r.get('ttft_seconds') is not None]
    gaps = [x for r in ok for x in r.get('inter_event_seconds', [])]
    usage = [r['usage']['completion_tokens'] for r in ok if r.get('usage') and r['usage'].get('completion_tokens') is not None]
    return {'count':len(records), 'success_count':len(ok), 'error_count':len(records)-len(ok), 'requests_per_second':len(records)/elapsed, 'success_per_second':len(ok)/elapsed, 'p50_seconds':percentile(lat,.5), 'p95_seconds':percentile(lat,.95), 'p99_seconds':percentile(lat,.99), 'ttft_p50_seconds':percentile(first,.5), 'ttft_p95_seconds':percentile(first,.95), 'inter_event_p50_seconds':percentile(gaps,.5), 'output_tokens_per_second':sum(usage)/elapsed if len(usage)==len(ok) and ok else None}
