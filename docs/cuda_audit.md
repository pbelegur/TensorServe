# CUDA source audit

This is a source-level review, not a successful compilation, sanitizer run or GPU correctness result.

`matmul.cu` bounds-checks output rows and columns; its tiled kernel zero-fills out-of-range input elements and synchronizes both before use and before the next tile overwrites shared memory. Index products use `size_t`. Inputs, outputs, streams and events have scoped cleanup, including partially created event sets. Both kernels compare every result to the CPU reference with absolute and relative tolerances, rejecting non-finite results. The reference loop is intentionally slow for large matrices.

`streams.cu` allocates separate device buffers per slot and uses pinned host arrays. Each output chunk occupies a distinct host range. A slot waits on its completion event before device storage is reused; all active slots synchronize before validation and destruction. Slot construction cleans up partial allocations. Overlap depends on hardware, driver and scheduling and must be demonstrated with a trace. The program currently reports one measured timing after warmup per stream configuration, insufficient for performance claims.

Outstanding validation: compile with the selected CUDA toolkit; run rectangular, irregular and tile-size cases; run `compute-sanitizer --tool memcheck` and `--tool racecheck`; compare to PyTorch with TF32 disabled; inspect stream timelines; verify resource cleanup and errors on real hardware. See [GPU readiness](../GPU_READINESS.md). CUDA timing and numerical correctness remain unverified until these checks pass.
