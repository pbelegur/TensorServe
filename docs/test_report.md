# Test and validation report

Date: 2026-12-15. Environment: Windows 11, Python 3.13.3; existing installed dependencies. The documented reproducible installation targets Python 3.12; a clean dependency install was not verified in this environment.

| Check | Result | Scope |
| --- | --- | --- |
| Existing suite before changes | 40 passed, 1 skipped | CPU; GPU test skipped |
| Suite after changes | 41 passed, 1 skipped | CPU, including mock dashboard endpoints and file extraction |
| Local mock gateway load | 100/100 HTTP 200; 92.50 successful requests/s; p50 34.39 ms, p95 72.59 ms, p99 85.78 ms | One closed-loop run, 4 concurrent requests, localhost, synthetic text. Mock placeholders, not model inference; no warmup or repetitions. |
| Kubernetes CPU and GPU configurations | Both rendered with kubectl client 1.34.1 / Kustomize 5.7.1 | Rendering only; schema validation is configured in CI and has not run locally; no cluster deployment |
| Fault handling | Existing tests cover bounded admission and 429, cancelled queue waiters, upstream failures, one retry, OOM no-retry, deadline, circuit open and recovery | Simulated upstream responses and controlled clocks; not a deployed engine or cluster |
| GPU, CUDA, vLLM | Not run | `nvidia-smi` and `nvcc` unavailable; no GPU inference, kernel, transfer, stream, TTFT, VRAM, utilization, or KV cache measurements |
| Docker | Not run | Docker client present; daemon access denied |

The mock load test used `python benchmarks/load_test.py --url http://127.0.0.1:8765 --requests 100 --concurrency 4 --words 20` against a local Uvicorn gateway. Successful response rate is total successes divided by elapsed wall time; latency percentiles use successful requests. The single short run is evidence of local behavior, not a capacity estimate.

At the time of the original local check, no remote was configured; tracked paths checked for common secret, model-weight and binary filename patterns matched only `.env.example`. This filename check is not a comprehensive secret scan or history audit. Existing untracked helper scripts and `.vscode` were left untouched for the owner to review before staging. Ignore rules now exclude common local environments, model weights, keys and build artifacts; ignored paths already tracked by Git would still need explicit removal from the index. Review file contents and history before publication. Existing dependencies are pinned in `requirements.txt`; no dependency vulnerability audit or clean installation was performed.
