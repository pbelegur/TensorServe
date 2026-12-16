# TensorServe — GPU-Accelerated LLM Serving Platform

TensorServe (formerly DocInfer) is an engineering prototype for document-oriented LLM serving, with a FastAPI gateway, an interactive console, vLLM integration, observability and standalone CUDA experiments. The default mock returns deterministic placeholders, not model inference. It is not production-ready. Existing `DOCINFER_*` configuration names and deployment identifiers are retained for compatibility.

Operator-supplied results include Tesla T4 CUDA and PyTorch measurements, a short direct vLLM benchmark, and a real GPU-backed gateway load test: 1,275 successes and zero failures across eight approximately 30-second trials. The supplied Colab notebook records a successful live file upload and summarization. A separate six-document extraction evaluation reported 7 of 15 exact pairs; its gateway commit and model revision are not recorded. See the [performance report](docs/performance_report.md) for provenance and limits.

## Quick start

Use Python 3.12 for the pinned dependency set; the existing Python 3.13 environment was used for the CPU tests without installing dependencies. On Linux or Windows PowerShell:

```powershell
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/doctor.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another shell:

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/summarize -H "Content-Type: application/json" -d '{"text":"Synthetic engineering report."}'
python -m pytest -q
python benchmarks/load_test.py --requests 20 --concurrency 4
```

The JSON endpoints `/v1/summarize` and `/v1/extract` accept `text` and optional `max_tokens`; `/v1/summarize/batch` accepts `documents`, and `/v1/summarize/file` accepts multipart `file` with a UTF-8 `.txt` or `.pdf`. `/health`, `/ready`, `/metrics`, `/v1/models`, and `/v1/gpu/status` are also available. Set `DOCINFER_API_KEY` and provide `X-API-Key` on `/v1/*` routes. Authentication is off by default for local development; protect health and metrics at the network boundary. Do not expose this prototype to untrusted traffic.

## Docker and GPU

`docker compose up --build` starts the mock gateway bound to localhost. On a Linux NVIDIA host with a working Docker daemon and NVIDIA Container Toolkit, set `DOCINFER_BACKEND=vllm` in `.env`, then run `docker compose --profile gpu --profile observability up --build`. Change the Grafana password in `.env`; Grafana and Prometheus bind to localhost. The vLLM container is internal to the Compose network and has a persistent model cache. `bash scripts/remote_gpu.sh` checks prerequisites; `bash scripts/run_gpu_experiments.sh` records preliminary raw runs after the service is ready. The Qwen model download and GPU resources are the operator's responsibility. The supplied Compose profile is a starting configuration, not a verified hardware fit; pin `MODEL_REVISION` to a tested commit before comparing runs. See the [vLLM 0.8.5 engine flags](https://docs.vllm.ai/en/v0.8.5/serving/engine_args.html) and [NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). No remote machine or paid resources are provisioned.

For CUDA, run `cmake -S cuda -B build/cuda` and `cmake --build build/cuda --config Release`, then run `build/cuda/matmul 127 131 129 --tile 16 --memory both --warmup 2 --iterations 10 --json cuda.json --csv cuda.csv` on the GPU host. Add `--memory pinned --async` for ordered asynchronous operations on one stream; this is not an overlap experiment. Use `ctest --test-dir build/cuda --output-on-failure` for irregular-shape checks. The custom kernels are standalone and do not run inside vLLM. `inference/pytorch_baseline/run.py` needs compatible Torch and Transformers installations and is unverified.

For the combined **unverified** GPU workflow on an existing NVIDIA host, set model and configuration variables, then run `bash scripts/full_gpu_run.sh --profile smoke --output benchmarks/results/my-run` (profiles: `smoke`, `standard`, `full`). Add `--dry-run` to inspect commands without GPU or Docker access, `--stage cuda` to run one stage after its prerequisites, or `--resume` to reuse successful stages and their artifacts. `--timeout` sets the per-command timeout. The workflow checks for one GPU and at least 14,000 MiB by default (`MIN_VRAM_MIB` overrides this threshold), runs benchmarks independently and cleans up its run-specific Compose project; model cache volumes are retained. Set `MODEL_REVISION` to an immutable model commit for reproducibility. Real lifecycle behavior remains unverified.

## Design and limits

Requests enter a bounded gateway semaphore and waiting capacity before reaching a pooled async vLLM client. A full queue returns 429. A deadline covers the HTTP request, and logs include generated request IDs, routes, status, and timing but no document content. Summarization reduces chunks hierarchically; extraction requires one chunk and validates an entities array of type/value string objects. The vLLM request uses JSON-schema constrained output; `DOCINFER_STRUCTURED_OUTPUT=guided_json` (the default) supports the bundled vLLM 0.8.5 image, while `structured_outputs` selects the vLLM 0.11.2 API. Unsupported configurations and invalid model responses fail rather than silently returning unstructured output. See the vLLM documentation for [0.8.5 guided JSON](https://docs.vllm.ai/en/v0.8.5.post1/features/structured_outputs.html) and [0.11.2 structured outputs](https://docs.vllm.ai/en/v0.11.2/serving/openai_compatible_server/). Document text is labeled untrusted in the model prompt; prompt instructions alone cannot guarantee isolation from prompt injection.

In vLLM mode, chunking asks the serving engine's `/tokenize` endpoint to count the complete chat prompt and reserves output tokens. This requires the same model and chat template to be used for tokenization and generation. The supplied extraction evaluation does not identify the gateway commit; repeat it with pinned provenance and test file extraction separately. Mock mode uses approximate UTF-8 byte chunks. PDF parsing uses PyMuPDF, or pypdf if PyMuPDF is unavailable; parsing is synchronous and lacks a sandbox. Request body limits are applied after framework parsing, and metrics/health are unauthenticated. One retry is used for selected transient upstream errors. A per-process circuit breaker protects generation calls, but not tokenization or readiness checks; state is not shared across workers. There is no per-tenant limit, production TLS, or complete shutdown and cancellation validation. Do not use with confidential or untrusted production documents without additional controls.

## Extraction accuracy evaluation

With a real vLLM-backed gateway running, evaluate the synthetic, labeled cases with:

```sh
python benchmarks/evaluate_extraction.py --url http://127.0.0.1:8000 --model-revision YOUR_MODEL_COMMIT --output extraction-evaluation.json
```

Set `DOCINFER_API_KEY` in the environment if the gateway requires it. The small [sample set](samples/extraction_evaluation.json) covers repeated fields, labels that also occur as values, identifiers, units, punctuation and text without pairs. The report compares case-sensitive field/value pairs as multisets, reports missing and extra pairs, exact document matches, request failures, and values absent from the source. Equivalent paraphrases and changed capitalization count as errors under this exact-copy contract. Precision covers successful requests; recall includes expected pairs from failed requests. A missing denominator is reported as null. Mock responses are rejected. The declared model revision is not independently verified, and this small synthetic evaluation is not a general accuracy benchmark. Review output manually, particularly ambiguous documents and prompt injection. See the [model limitations](docs/performance_report.md#extraction-accuracy-and-model-limitations).

## Status

See [BUILD_LOG.md](BUILD_LOG.md) for local checks and the [performance report](docs/performance_report.md) for operator-supplied measurements and pending validation. CUDA exports include raw transfer, kernel and wall timings. The gateway load generator reports application-level closed-loop latency and request rates. The direct inference script reports streaming first-content and inter-event timing, which are not necessarily one event per token. Its overload mode schedules arrivals without waiting for previous requests; client scheduling and resource limits still affect achieved arrival rate, which should be measured on the target host. See [metrics](docs/metrics.md) and the [GPU runbook](docs/runbooks/gpu.md).

Use [GPU_READINESS.md](GPU_READINESS.md) for exact GPU validation commands and pass criteria. The comparison tool rejects artifacts with mismatched workload metadata; it does not independently verify a running engine's model revision or precision.

Generate a report from a recorded run with `python benchmarks/generate_report.py --input benchmarks/results/my-run --output benchmarks/results/my-run`. It requires provenance and origin labels, marks absent measurements pending, and rejects synthetic inputs unless `--allow-synthetic` is provided. Origin labels are not cryptographic proof; inspect raw artifacts and configuration before publishing results.

## Interactive console and local CPU mode

Open **http://127.0.0.1:8000/** after the quick-start command. The console calls the same gateway endpoints as API clients, supports TXT/PDF or pasted text, extraction or summarization, and up to 16 concurrent requests. It displays individual browser-observed latencies, admission counts, and gateway-host NVML GPU readings when available. `/v1/extract/file` accepts the same uploads as `/v1/summarize/file`; `/v1/queue` reports process-local active, waiting and capacity counts. Multiple workers or replicas have independent queues. The default mock returns placeholders and performs no model inference. No Docker, GPU, cloud account, or paid service is needed for this mode.

## Kubernetes (local or existing cluster only)

Render configurations with `kubectl kustomize infrastructure/kubernetes/cpu` or `kubectl kustomize infrastructure/kubernetes/gpu`. Build the gateway image as `docinfer-gateway:local` and make it available to your cluster nodes before applying with `kubectl apply -k infrastructure/kubernetes/cpu` or the GPU directory. Use `kubectl port-forward service/docinfer-gateway 8000:8000` to access the console. The CPU configuration uses mock inference. The GPU configuration requires an existing compatible NVIDIA GPU, driver and Kubernetes device plugin, and model download access; it requests one GPU. The gateway HPA requires a metrics server and resource requests; it scales gateway replicas, not GPUs. Each replica has a separate admission queue. Set authentication and network restrictions before exposing the service. The model image and resource sizing are starting points, not verified deployment claims. No cluster or paid resource is provisioned by this repository.

## Native GPU validation / Colab

On an existing compatible Linux CUDA host or a Colab runtime with a GPU and `nvcc`, install CMake and the Python requirements, then run `bash scripts/native_gpu_validation.sh`. It records hardware/toolchain details, compiles and tests the existing CUDA examples, compares pageable and pinned transfers, and records single versus multi-stream execution. It does not claim overlap from timings alone. To also check a separately started, compatible vLLM server, set `VLLM_URL` and `DOCINFER_MODEL` before running the script. It checks for successful streaming content and saves engine metrics; missing metrics remain unavailable. Colab GPU availability is not guaranteed. See [GPU runbook](docs/runbooks/gpu.md) and [test report](docs/test_report.md).

## Architecture Diagram
<img width="2200" height="1375" alt="image" src="https://github.com/user-attachments/assets/8389f2c6-fad1-45b0-8dec-b4bcf2300253" />

