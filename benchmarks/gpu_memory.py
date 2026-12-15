"""Measure actual PyTorch CUDA allocator behavior in a fresh process."""
import argparse
import json
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mib', type=int, default=64)
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.mib <= 512:
        parser.error('allocation must be between 1 and 512 MiB')
    import torch
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable; no GPU measurement made')
    torch.cuda.set_device(args.device)
    if args.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported(): raise SystemExit('BF16 unsupported')
    def snapshot(label):
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return {'label': label, 'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved(), 'device_free': free, 'device_total': total}
    before = snapshot('before')
    if args.mib * 1048576 > before['device_free'] // 4: raise SystemExit('Allocation exceeds conservative one-quarter free-memory limit')
    dtype = getattr(torch, args.dtype)
    element_size = torch.empty((), dtype=dtype).element_size()
    tensor = torch.ones(args.mib * 1048576 // element_size, dtype=dtype, device='cuda')
    allocated = snapshot('live_tensor')
    torch.cuda.empty_cache()
    live_cleared = snapshot('empty_cache_with_live_tensor')
    del tensor
    deleted = snapshot('after_delete')
    torch.cuda.empty_cache()
    cleared = snapshot('after_empty_cache')
    print(json.dumps({'timestamp': time.time(), 'device': torch.cuda.get_device_name(args.device), 'dtype': args.dtype, 'samples': [before, allocated, live_cleared, deleted, cleared]}, indent=2))

if __name__ == '__main__': main()
