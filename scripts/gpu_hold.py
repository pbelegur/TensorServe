"""Bounded GPU allocation held in a separate process for a fault experiment."""
import argparse
import json
import sys
import time

def main():
    p=argparse.ArgumentParser();p.add_argument('--mib',type=int,required=True);p.add_argument('--seconds',type=float,default=30);a=p.parse_args()
    if not 1<=a.mib<=512 or not 0<a.seconds<=60: p.error('allocation limits exceeded')
    import torch
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    free,total=torch.cuda.mem_get_info()
    if a.mib*1048576>free//4: raise SystemExit('allocation exceeds one-quarter free VRAM')
    tensor=torch.ones(a.mib*1048576//4,device='cuda',dtype=torch.float32)
    torch.cuda.synchronize()
    print(json.dumps({'allocated_bytes':torch.cuda.memory_allocated(),'free_before':free,'total':total}),flush=True)
    time.sleep(a.seconds)
    del tensor

if __name__=='__main__': main()
