# Performance report

Status: **pending GPU measurements**. No GPU throughput, utilization, memory, latency, speedup, or reliability results have been measured.

Environment inspected: Windows 11, Python 3.13.3, Docker client 29.9.2; `nvidia-smi` and `nvcc` unavailable. Docker daemon unreachable. GPU model, VRAM, driver, CUDA runtime, and WSL status are unknown.

Required future experiments: record exact hardware and software versions, model revision and precision, warmup, repetitions, raw samples, workload and concurrency; measure CPU and CUDA transfer/kernel times, naive versus tiled, PyTorch versus vLLM, request latency and throughput, GPU memory and KV cache utilization, and reliability scenarios. Change one parameter at a time. Measurements and conclusions remain pending.

The theoretical KV calculation in `benchmarks/kv_cache.py` assumes two tensors, uniform layers and full cached tokens. GQA changes KV-head count; tensor parallelism changes per-device placement; engine blocks, cache dtype and overhead change actual allocation.
