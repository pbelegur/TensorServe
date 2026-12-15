"""Create an SVG from actual streaming benchmark JSON files (or explicitly labeled synthetic data)."""
import argparse
import html
import json
from pathlib import Path

def make_chart(points, label, axis='successful requests/s'):
    if not points: raise ValueError('no measured points')
    points = sorted(points)
    max_x = max(x for x, _ in points) or 1
    max_y = max(y for _, y in points) or 1
    xy = [(70 + x/max_x*640, 350-y/max_y*270) for x, y in points]
    path = ' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
    circles = ''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" />' for x,y in xy)
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="410"><rect width="100%" height="100%" fill="white"/><text x="70" y="30">{html.escape(label)}</text><path d="M70 65 V350 H710" fill="none" stroke="black"/><polyline points="{path}" fill="none" stroke="blue"/>{circles}<text x="280" y="395">Concurrency (max {max_x})</text><text x="75" y="58">{html.escape(axis)} (max {max_y:.2f})</text></svg>'

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('inputs', nargs='+'); p.add_argument('--output', required=True); p.add_argument('--synthetic', action='store_true'); p.add_argument('--metric',choices=['throughput','latency'],default='throughput')
    a=p.parse_args(); points=[]
    for filename in a.inputs:
        data=json.loads(Path(filename).read_text(encoding='utf-8'))
        value=data['summary']['success_per_second' if a.metric=='throughput' else 'p95_seconds']
        if value is not None: points.append((data['concurrency'],value))
    Path(a.output).write_text(make_chart(points, 'SYNTHETIC DATA' if a.synthetic else 'Measured vLLM '+a.metric, 'successful requests/s' if a.metric=='throughput' else 'p95 seconds'),encoding='utf-8')
