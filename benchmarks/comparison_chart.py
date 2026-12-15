"""SVG chart from normalized comparison rows; no interpolation or fabricated samples."""
import argparse
import html
import json
import math
from pathlib import Path

def render(rows,metric='requests_per_second'):
    points=[r for r in rows if r.get(metric) is not None]
    if not points or any(not math.isfinite(r[metric]) or r[metric]<0 or r['concurrency']<1 for r in points): raise ValueError('invalid comparison points')
    maxx=max(r['concurrency'] for r in points); maxy=max(r[metric] for r in points) or 1
    colors={'vllm':'#1261a0','pytorch_sequential':'#b04718','pytorch_static':'#28823c'}
    shapes=[]
    for r in points:
        x=70+640*r['concurrency']/maxx; y=340-270*r[metric]/maxy
        label=html.escape(r['backend']); color=colors.get(r['backend'],'#333')
        shapes.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"><title>{label}: {r[metric]:.3f}</title></circle>')
    legend='; '.join(f'{k}: {v}' for k,v in colors.items())
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="410"><rect width="100%" height="100%" fill="white"/><text x="70" y="30">{html.escape(metric)} by concurrency</text><path d="M70 65 V340 H710" fill="none" stroke="black"/>{"".join(shapes)}<text x="70" y="370">{html.escape(legend)}</text><text x="70" y="395">Static batch duration and HTTP latency are not equivalent.</text></svg>'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',required=True);p.add_argument('--metric',default='requests_per_second',choices=['requests_per_second','p95_seconds']);a=p.parse_args()
    Path(a.output).write_text(render(json.loads(Path(a.input).read_text(encoding='utf-8'))['rows'],a.metric),encoding='utf-8')
