# DocInfer completion checklist

Items are checked only after implementation and applicable local tests. GPU execution remains a separate validation step.

- [x] Implement smoke, standard and full GPU profiles. Mocked/dry-run checks passed; GPU execution remains unverified.
- [x] Implement individually selectable, resumable stages with failure records and isolated cleanup. Mocked orchestration checks passed; real container cleanup remains unverified.
- [ ] Automate vLLM parameter sweeps and record actual configuration and measurements.
- [ ] Verify model revision, tokenizer and precision at runtime where the server exposes evidence; label unavailable evidence.
- [x] Implement shared-manifest PyTorch versus vLLM comparison, compatibility checks and charts; synthetic CPU checks passed. Engine revision/precision and actual workload behavior remain GPU-host validation items.
- [x] Implement bounded overload, cancellation, delayed-upstream timeout, GPU allocation pressure and backend recovery experiments with cleanup and simulated orchestration tests. Live service/GPU validation and server-side cancellation evidence remain pending.
- [x] Generate an artifact-based report and throughput/latency charts with missing sections marked pending and synthetic origins labeled. Real GPU artifacts and report output remain unverified.
- [ ] Audit CUDA memory safety, synchronization and numerical correctness; add applicable regression checks. Source review: [docs/cuda_audit.md](docs/cuda_audit.md); compilation, sanitizer and GPU correctness remain pending.
- [ ] Add missing integration tests and configuration validation while preserving existing tests.
- [ ] Update README.md, BUILD_LOG.md and GPU_READINESS.md with exact commands, validation state and limitations.
- [ ] Execute GPU-dependent tests on real hardware; never mark skipped tests as GPU validation.
