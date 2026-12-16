# TensorServe performance report

These operator-supplied artifacts record experiments on a Tesla T4 (15,360 MiB), NVIDIA driver 580.82.07 and CUDA compiler 13.0.88. They are historical evidence, not measurements performed on this workstation. The first three archives are cumulative exports of the **same** CUDA samples; the fourth contains a separate direct vLLM and CUDA run. They are not independent repetitions. Archive names, SHA-256 hashes and contents are documented in [the evidence index](../benchmarks/evidence/README.md).

## CUDA matrix multiplication

For the 1024 ? 1024 ? 1024 run, 20 samples per method with pageable memory yielded the following medians from [matmul_1024.json](../benchmarks/evidence/gpu-results-2/matmul_1024.json):

| Method | Kernel ms | Host to device ms | Device to host ms | End-to-end ms |
| --- | ---: | ---: | ---: | ---: |
| Naive | 7.467 | 1.829 | 0.773 | 10.040 |
| Tiled | 2.961 | 1.824 | 0.768 | 5.556 |

The CPU reference is 4044.15 ms; CPU reference and GPU kernel timings cover different execution paths. A separate pinned-memory experiment and pageable-memory experiment are in the raw files, but were collected in different runs and are not a controlled performance comparison. The [correctness log](../benchmarks/evidence/gpu-results-2/cuda_correctness.txt) records four passing CUDA tests on that environment. The standalone CUDA code is not part of vLLM inference. The stream timings in the archives are single observations and do not prove transfer/compute overlap.

## PyTorch batching

[PyTorch evidence](../benchmarks/evidence/gpu-results-2/pytorch_batching.json) records Qwen/Qwen2.5-0.5B-Instruct, FP16, eight requests, 64 output tokens per request and three repeats. Median output throughput was 37.76, 63.06, 142.60 and 278.85 tokens/s at batch sizes 1, 2, 4 and 8, respectively. The model revision is not recorded. These figures are from offline batching and are not directly comparable to the vLLM request benchmark below.

## Direct vLLM experiment

The [raw run](../benchmarks/evidence/gpu-results-3/vllm-1.json) records 20 successful direct vLLM requests at concurrency 4 over 1.013 seconds: 19.74 requests/s, 138.15 output tokens/s, p50 196.63 ms and p95 220.83 ms. It used Qwen/Qwen2.5-0.5B-Instruct, a 128-token output limit, greedy sampling, and a short prompt; recorded completions were seven tokens each. One warmup request was recorded. The server log reports vLLM 0.11.2 and FP16, while the artifact labels runtime precision and revision unverified; revision `main` is mutable. Timestamp and provenance are operator-supplied. This is a short direct engine run, not a gateway, sustained concurrency, production capacity or reliability result. TTFT and streaming inter-event samples are in the raw data; events are not necessarily individual tokens.

## Validation still needed

- **Live gateway:** exercise tokenization, chunking, summarization and extraction end to end against the actual configured vLLM server; validate errors, timeouts, cancellation and authentication under real traffic.
- **Sustained GPU load:** repeat longer concurrency and overload sweeps with pinned model revision, workload, warmup and independent trials; collect gateway latency, errors, GPU utilization, VRAM and KV-cache samples, and examine tail latency and recovery.
- Validate the supplied Docker and Kubernetes configurations on the target hardware; compare PyTorch and vLLM only with matched workloads and methodology. Validate CUDA stream overlap with a profiler. Theoretical KV estimates in `benchmarks/kv_cache.py` are not observed cache occupancy.

## Local CPU mock

One prior localhost closed-loop run of 100 synthetic requests at concurrency 4 recorded 100 successes, 92.50 successes/s and p50/p95/p99 of 34.39/72.59/85.78 ms. This unrepeated placeholder gateway test does not measure model or GPU inference. See [test report](test_report.md).
