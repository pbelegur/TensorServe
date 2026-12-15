# Build log

## 2026-12-07 — initial implementation

- Inspected empty workspace and host before attempting installation. Windows 11 build 26300, Python 3.13.3, Docker client 29.9.2; Docker daemon unavailable, `nvidia-smi` and `nvcc` not found. WSL status and video controller query returned access denied. GPU and driver are unknown, not proof of absent hardware.
- Existing Python packages supported running the gateway tests. PyMuPDF was absent. `pip install PyMuPDF==1.25.5` failed with no matching distribution available in this environment; PDF execution is unverified. Pinned requirements were not installed as a complete environment.
- Implemented mock API, byte-budget chunking, admission control, HTTP client, health and metrics, simple load generator, KV estimate, Compose draft, standalone CUDA matmul, and standalone PyTorch baseline. No GPU code or container was executed. Model revision and compatible GPU stack still require selection and validation.
- CPU tests: 5 passed. Pytest emitted a cache creation access warning. Compose configuration parsed with `docker compose config --quiet`; image build and runtime were not checked.
- A subsequent root-level test collection encountered an inaccessible pytest temporary cache directory left by the first run. Configured pytest to collect only `tests/` and disable its cache provider; the inaccessible directory was not removed.
- This is partial work, not the requested completed platform. Missing or incomplete: exact tokenizer-aware budgeting, robust JSON schema, retries/circuit breaker, isolated parsing, actual GPU measurements, repeated CUDA benchmark and transfers, complete PyTorch comparisons, full traffic patterns and streaming metrics, Grafana/Prometheus deployment and alerts, NVML exporter, failure experiments, incident runbooks, extensive documentation, and GPU CI. Treat all GPU-related code as unverified.

## 2026-12-07 — PDF and tokenization phase

- Pip is configured with `PIP_NO_INDEX=1`; overriding it exposed a proxy at 127.0.0.1:9 that refused connections. PyMuPDF cannot be installed in this execution environment. Existing pypdf 6.21.4 is used as an equivalent PDF fallback; synthetic PDF extraction and malformed PDF handling passed on that path. PyMuPDF remains preferred when installed, but was not tested.
- vLLM requests now count each complete chat prompt through the vLLM 0.8.5 `/tokenize` endpoint, including the chat template, reserving output tokens before sending inference. A mocked upstream verifies chunk reconstruction and budget enforcement; a real vLLM server was unavailable. Mock mode retains byte-based splitting, explicitly not model tokenization.
- CPU suite: 7 passed. WSL commands returned access denied, Docker daemon is unavailable, `nvidia-smi` and `nvcc` remain absent. These results do not prove the host lacks a GPU.

## 2026-12-07 — deployment, observability, and reliability phase

- Expanded vLLM configuration and added Prometheus scrape and alert configuration, a four-panel provisioned Grafana dashboard, allocator experiment, direct streaming benchmark draft, remote GPU preflight and initial experiment scripts. Compose with both profiles parses successfully and dashboard JSON is syntactically valid. Docker daemon unavailable: no image, Prometheus, Grafana, model, or GPU runtime validation was possible. GPU utilization dashboard/exporter, several alert rules, full CUDA transfer benchmarks, and thorough remote reproducibility remain outstanding.
- Added a bounded transient retry; simulated tests confirm a 503 recovery and that a 503 containing an out-of-memory message is not retried. Cancellation of a waiting admission releases capacity. Full restart, deadline, overload and client disconnect experiments remain outstanding.
- CPU suite: 9 passed. No GPU performance result has been recorded. CUDA and PyTorch implementations remain incomplete and unverified; their scripts must not be described as a completed baseline or benchmark suite.

## 2026-12-07 — measurement drafts and final CPU checks

- Added one warmup and ten event-timed kernel runs with a median to the CUDA experiment and repeated timed generation to the PyTorch draft. Neither was executed: CUDA, driver and model access are unavailable in this environment. Transfer timing, GPU correctness against PyTorch, raw CUDA samples, and controlled cross-backend comparisons remain outstanding.
- Added 34 interview questions and a project explanation, and simulated readiness failure and request-deadline tests. The final CPU suite passed: 11 tests. Python compile checks, Grafana JSON parsing and Compose profile configuration parsing passed. The KV estimator returned 480 bytes for layers=2, KV heads=3, head dimension=4, element bytes=2, tokens=5, matching the arithmetic formula; this is not a measured GPU allocation.
- Remaining external blockers: network/package access is disabled by the environment, Docker daemon is unreachable, WSL returns access denied, and no NVIDIA tools are visible. Actual GPU availability, driver version, VRAM, model download and all GPU performance results remain unknown. Remote scripts prepare commands but have not been tested on a remote GPU host.

## 2026-12-07 — CUDA benchmark implementation

- Extended standalone kernels with 8/16/32 tile selection, irregular shapes, CPU verification, warmups and raw repeated timings, pageable/pinned host allocation, optional ordered asynchronous stream, CSV/JSON export, CUDA error checks and a CUDA development image. CTest cases cover rectangular and irregular shapes. GPU compilation/execution and numerical correctness remain unverified because the NVIDIA toolkit and Docker daemon are unavailable; an asynchronous stream alone does not demonstrate copy/compute overlap. Pageable transfer event timings include staging and may include host synchronization effects.
- Existing CPU suite after CUDA changes: 11 passed. No CUDA test ran.

## 2026-12-07 — baseline, observability and reliability

- Added repeated sequential/static PyTorch generation with warmup and allocator measurements, direct streaming summary calculations, synthetic arithmetic tests, chart generation, NVML collector with synthetic tests, additional dashboard panels, alerts and a per-process circuit breaker. Tests for retry exhaustion and circuit recovery use simulated backends; actual vLLM and NVML integration are unverified.
- Added a CUDA GPU test (skipped without NVIDIA tooling), GPU CI workflow, CUDA image and `scripts/full_gpu_run.sh`. Remote workflow has not been run; GPU checks, real metrics, container builds, model download, failure injection and the final performance report remain pending. `--pattern overload` limits concurrent client operations and queues arrivals in the client; it is not a fully open-loop load generator.

## 2026-12-07 — final local validation

- Final CPU suite: **19 passed, 1 skipped**. The skip is the GPU-dependent PyTorch/CUDA test and is not GPU validation. Tests use simulated upstreams and synthetic benchmark/exporter inputs. Python compile checks, dashboard JSON parsing and Compose configuration parsing passed. Container builds, Promtool and GPU CI were not run: the previously observed Docker and GPU blockers remain.
- The remote workflow now records GPU/driver/VRAM details, checks a configurable single-GPU memory threshold, collects engine and NVML metrics, runs synthetic requests and produces a preliminary report based on result files. This entire workflow is implemented but unverified. Live restart/fault injection, a fully open-loop overload generator, controlled cross-backend experiments, overlap across multiple CUDA streams, and a complete performance report remain unimplemented. No GPU numbers were generated.
- CUDA build and numerical validation, real NVML metrics, vLLM model/tokenizer compatibility and all hardware-dependent performance claims remain blocked on a compatible GPU host with working Docker, NVIDIA Container Toolkit and model/image download access. CPU tests cannot establish these properties.
- Follow-up: overload mode now schedules a bounded number of requests at the offered rate independently of earlier completions; actual achieved arrival times and behavior under load are not yet validated. The earlier closed-loop limitation no longer describes that mode.

## 2026-12-07 — comparison and GPU readiness follow-up

- Inspected the existing gateway, CUDA code, benchmarks, observability configuration and remote workflow. Added configuration metadata and a normalization tool that rejects mismatched model, declared revision, dtype, prompt hash, output limit and sampling settings. A synthetic fixture checks rejection and calculations. vLLM metadata is operator-declared, not independently proven; batch timing and request latency are not equivalent, and NVML utilization and vLLM memory are not yet integrated into standardized comparison rows.
- Added an independent chunked multi-stream CUDA experiment with pinned buffers, per-stream storage, completion events, synchronization before slot reuse and CPU-reference checks. Added a warmup and single-versus-multi-stream wall-time comparison. GPU compilation, memory sanitizer, numerical checks, actual overlap and timings are unverified.
- Added `memory_sweep.py` for real metric snapshots and explicit workload/engine metadata, plus a synthetic parser test. Snapshots can miss peaks and preallocated VRAM must not be interpreted as occupied KV cache. Engine parameter sweep/restart automation is still missing.
- Added an opt-in restart experiment, isolated-project guard and cleanup attempt; its control flow was tested with a synthetic backend, not a real Docker kill or recovery. Added isolated Compose project cleanup to `full_gpu_run.sh`; live process/container cleanup has not been validated. Stage profiles, independent resumability, complete fault injection and automated memory-parameter sweeps remain incomplete.
- Expanded preliminary report generation from CUDA and stream artifacts, added `GPU_READINESS.md` with commands and pass criteria, and fixed partial CUDA event-construction cleanup. Final local validation: **23 passed, 1 GPU test skipped**; Python compilation, dashboard JSON parsing and Compose configuration parsing passed. Docker builds, Promtool, model download, CUDA tests and all actual GPU metrics remain unverified due to previously recorded external blockers. No performance measurements were fabricated.

## 2026-12-07 — checklist and targeted follow-up

- Created `COMPLETION_CHECKLIST.md` before implementation. Added smoke, standard and full workload selections to the existing GPU script, but stage-level selection and resumability are not implemented. The profile paths have not been exercised against GPU hardware.
- Added an isolated one-variable-at-a-time vLLM engine sweep with cleanup restoration, a runtime served-model and tokenizer-sample comparison, and bounded overload, timeout, cancellation and isolated GPU allocation probes. The API does not establish actual weight revision or precision; the verification output explicitly labels both unverified. Parameter sweeps and fault probes were not run against a live deployment. The allocation probe does not create sustained overlapping pressure or intentionally OOM the GPU.
- Added synthetic unit checks for sweep planning, runtime tokenizer evidence and HTTP probes. Final CPU validation: **26 passed, 1 GPU test skipped**; Python compilation, dashboard JSON parsing and Compose configuration parsing passed. A syntax-only attempt using Git Bash failed before parsing with Windows access denied creating its signal pipe; no shell execution result is claimed. Docker build, Promtool, CUDA compile/sanitizer and real service/GPU validation remain blocked by previously documented environment constraints.
- Source-audited CUDA lifetime, bounds, synchronization and error paths in `docs/cuda_audit.md`; actual compilation, sanitizer, numerical correctness and overlap remain unverified. Stage-level resumability, complete workload/engine sweeps, authoritative runtime revision and precision verification where available, controlled cross-backend timing, comprehensive live fault experiments, and full report automation remain open. Checklist items stay unchecked where their full requirements remain unfinished.

## 2026-12-08 — resumable workflow

- Refactored the shell entry point to a Python workflow with profile selection, per-stage commands/logs, persisted state and configuration signature, dependency checks, configurable command timeout, resume, dry-run, and isolated-project cleanup. CUDA and baseline one-off containers are explicitly removed after client failure. GPU runtime and real Docker cleanup remain unverified.
- Added mocked stage ordering, failure, resume, cleanup and dependency tests. The initial run failed because pytest's system temporary directory was inaccessible; tests now use a workspace-local fixture. Final full suite after this task: **30 passed, 1 GPU test skipped**. `python scripts/gpu_workflow.py --profile smoke --dry-run --stage cuda` passed without GPU or Docker access.

## 2026-12-08 — shared comparison workload

- Added a canonical deterministic workload manifest used by the GPU workflow's vLLM and PyTorch commands, strict manifest compatibility checking for the comparison CLI, explicit unverified vLLM runtime revision/precision labels, normalized results and a comparison SVG. Sequential concurrency is reported as one; static-batch duration is explicitly distinguished from per-request HTTP latency.
- Synthetic manifest, mismatch and comparison-chart tests added. Full suite after this task: **33 passed, 1 GPU test skipped**. No real backend execution, model artifact identity, GPU utilization comparison or performance result has been verified here.

## 2026-12-08 — fault experiment orchestration

- Added readiness, gateway metrics and pass/fail fields around bounded overload and queue saturation, client cancellation and timeout probes. Added an isolated bounded GPU allocation process held during traffic and terminated in cleanup, and an opt-in delayed-upstream proxy with gateway restoration and proxy removal. Restart probes now capture gateway metrics and recovery outcome.
- Simulated HTTP proxy, pressure process and upstream restart/restore control flow in CPU tests. Full suite after this task: **36 passed, 1 GPU test skipped**. No live Docker restart, upstream timeout, NVML/GPU pressure or server-side cancellation was validated. Client cancellation is not evidence that the server stopped inference; a bounded GPU allocation is not an OOM test.

## 2026-12-08 — report automation

- Added an artifact-directory report command that requires explicit measured/synthetic provenance, rejects mismatched origins and incompatible complete benchmark sets, labels synthetic reports and charts, and marks missing data pending. It collects available hardware/software, CUDA, stream, inference, GPU/KV and fault artifacts without inventing missing values. Origin labels are operational metadata, not cryptographic proof.
- Synthetic tests cover missing provenance, invalid JSON, mismatched origin and incompatible workload artifacts. Initial full suite after report changes: **38 passed, 1 GPU test skipped**; a later final run includes the additional incompatibility regression. No report based on real GPU artifacts was produced.

## 2026-12-08 — final local checks

- Final `python -m pytest -q`: **40 passed, 1 GPU test skipped**. Python compilation, dashboard JSON parsing and Compose configuration parsing passed. Added timeout cleanup and incompatible-artifact regression checks. Fault scripts now record failed outcomes and return nonzero on failed probes.
- Full workflow, CUDA programs, real GPU pressure, delayed proxy deployment, live restart, GPU/KV metrics and generated report from real measurements remain unverified. GPU runtime revision and precision are explicitly unverified; tokenizer verification covers only sample prompts. Report provenance is a label, not cryptographic attestation. Docker builds, GPU tools and network operations were not retried after the recorded environment blockers.
