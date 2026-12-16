# TensorServe performance report

These operator-supplied artifacts record experiments on a Tesla T4 (15,360 MiB), NVIDIA driver 580.82.07 and CUDA compiler 13.0.88. They are historical evidence, not measurements performed on this workstation. The first three archives are cumulative exports of the **same** CUDA samples; the fourth contains a separate direct vLLM and CUDA run. They are not independent repetitions. Archive names, SHA-256 hashes and contents are documented in [the evidence index](../benchmarks/evidence/README.md).

## CUDA matrix multiplication

For the 1024 × 1024 × 1024 run, 20 samples per method with pageable memory yielded the following medians from [matmul_1024.json](../benchmarks/evidence/gpu-results-2/matmul_1024.json):

| Method | Kernel ms | Host to device ms | Device to host ms | End-to-end ms |
| --- | ---: | ---: | ---: | ---: |
| Naive | 7.467 | 1.829 | 0.773 | 10.040 |
| Tiled | 2.961 | 1.824 | 0.768 | 5.556 |

The CPU reference is 4044.15 ms; CPU reference and GPU kernel timings cover different execution paths. A separate pinned-memory experiment and pageable-memory experiment are in the raw files, but were collected in different runs and are not a controlled performance comparison. The [correctness log](../benchmarks/evidence/gpu-results-2/cuda_correctness.txt) records four passing CUDA tests on that environment. The standalone CUDA code is not part of vLLM inference. The stream timings in the archives are single observations and do not prove transfer/compute overlap.

## PyTorch batching

[PyTorch evidence](../benchmarks/evidence/gpu-results-2/pytorch_batching.json) records Qwen/Qwen2.5-0.5B-Instruct, FP16, eight requests, 64 output tokens per request and three repeats. Median output throughput was 37.76, 63.06, 142.60 and 278.85 tokens/s at batch sizes 1, 2, 4 and 8, respectively. The model revision is not recorded. These figures are from offline batching and are not directly comparable to the vLLM request benchmark below.

## Direct vLLM experiment

The [raw run](../benchmarks/evidence/gpu-results-3/vllm-1.json) records 20 successful direct vLLM requests at concurrency 4 over 1.013 seconds: 19.74 requests/s, 138.15 output tokens/s, p50 196.63 ms and p95 220.83 ms. It used Qwen/Qwen2.5-0.5B-Instruct, a 128-token output limit, greedy sampling, and a short prompt; recorded completions were seven tokens each. One warmup request was recorded. The server log reports vLLM 0.11.2 and FP16, while the artifact labels runtime precision and revision unverified; revision `main` is mutable. Timestamp and provenance are operator-supplied. This is a short direct engine run, not a gateway, sustained concurrency, production capacity or reliability result. TTFT and streaming inter-event samples are in the raw data; events are not necessarily individual tokens.

## Live gateway load test

The operator-supplied [raw load test](../benchmarks/evidence/TensorServe_Load_Test.json) contains eight trials, two per concurrency level, each targeting 30 seconds (observed durations 30.21–31.07 seconds). All 1,275 recorded requests succeeded with zero failures. Each trial is shown separately; these rates and percentiles are not pooled.

| Concurrency | Trial | Successful requests | Requests/s | p50 ms | p95 ms | p99 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 63 | 2.08 | 447.76 | 563.44 | 943.19 |
| 1 | 2 | 65 | 2.15 | 442.67 | 589.56 | 759.98 |
| 2 | 1 | 120 | 3.97 | 477.42 | 639.04 | 659.71 |
| 2 | 2 | 120 | 3.97 | 480.44 | 643.20 | 700.67 |
| 4 | 1 | 225 | 7.43 | 508.28 | 679.50 | 725.29 |
| 4 | 2 | 225 | 7.39 | 509.58 | 685.31 | 748.30 |
| 8 | 1 | 227 | 7.31 | 1017.17 | 1326.40 | 1375.15 |
| 8 | 2 | 230 | 7.43 | 1007.66 | 1309.60 | 1525.70 |

The [Colab notebook](../DocInfer_GPU_Validation.ipynb) records the same trial summaries and shows a native Tesla T4 runtime, Qwen/Qwen2.5-0.5B-Instruct, the gateway `/v1/summarize` endpoint, a synthetic incident prompt, a 128-token output limit, and gateway concurrency 4 with queue 8. The raw JSON itself contains only status, latency and summaries. The model revision was configured as mutable `main`; an independently verified immutable revision, actual output token counts and load-test warmup are not recorded. These short closed-loop trials are workload-specific, not a general capacity or reliability guarantee. They do not measure extraction correctness.

The notebook records a live `incident.txt` upload to `/v1/summarize/file` returning HTTP 200, backend `vllm` and a summary of the synthetic incident. Its pre-fix `/v1/extract` request returned 502 for invalid JSON. A subsequent direct vLLM request using `structured_outputs` and the entities schema returned HTTP 200 with service, priority and MTTR entities; the user identifies that engine as vLLM 0.11.2. This direct-engine success did not validate extraction through the gateway after this change. These are saved notebook outputs, not tests rerun on this workstation.

## Extraction accuracy and model limitations

The saved Qwen2.5-0.5B-Instruct direct-engine example returned the three values `Payments`, `P1` and `18 minutes`, but rendered the source field names `Service`, `Priority` and `MTTR` as lowercase `service`, `priority` and `mttr`. That one example used an earlier, generic prompt and did not test the new exact-copy prompt. The earlier gateway request also failed with invalid JSON before the structured-output fix. These observations show that the saved run does not establish exact field-name preservation or successful gateway extraction; they do not establish an accuracy rate or failure frequency for the model.

An operator-supplied [extraction evaluation](../benchmarks/evidence/extraction_accuracy.json), recorded at 2026-12-16 06:29 UTC, identifies the model as Qwen/Qwen2.5-0.5B-Instruct and a 256-token output limit. All six requests are reported successful; one document matched exactly. Exact case-sensitive matching found **7 of 15 expected pairs** among 15 predicted pairs, giving **46.7% precision and 46.7% recall** on this small synthetic set. The dataset hash matches the repository's [six sample documents](../samples/extraction_evaluation.json). These metrics count changed field names as errors even when their associated values match.

The incident and repeated-owner cases each omitted one field. The invoice and mixed-separator cases retained the expected values but changed all three field names in each case. The field-as-value case matched all three pairs. The no-pair case produced two invented values absent from the source. The artifact does not record the gateway source commit, model revision, hardware, or structured-output mode; it cannot independently establish which prompt version ran or support a GPU-specific accuracy claim. This single small run is not a general accuracy estimate.

Schema-constrained generation validates shape, not semantic completeness or exact copying. Follow the [evaluation instructions](../README.md#extraction-accuracy-evaluation) to repeat the test with a recorded gateway commit, pinned model revision and execution environment; add representative documents and manual review for the target workload.

## Validation still needed

- **Live gateway extraction:** repeat the text evaluation with the gateway commit and model revision recorded, and validate file extraction separately. Exercise failures, timeouts, cancellation and authentication under real traffic. The supplied evaluation does not establish the deployed commit or file-extraction behavior.
- **Further GPU load:** repeat longer concurrency and overload sweeps with pinned model revision, workload, warmup and independent trials; collect gateway latency, errors, GPU utilization, VRAM and KV-cache samples, and examine tail latency and recovery.
- Validate the supplied Docker and Kubernetes configurations on the target hardware; compare PyTorch and vLLM only with matched workloads and methodology. Validate CUDA stream overlap with a profiler. Theoretical KV estimates in `benchmarks/kv_cache.py` are not observed cache occupancy.

## Local CPU mock

One prior localhost closed-loop run of 100 synthetic requests at concurrency 4 recorded 100 successes, 92.50 successes/s and p50/p95/p99 of 34.39/72.59/85.78 ms. This unrepeated placeholder gateway test does not measure model or GPU inference. See [test report](test_report.md).
