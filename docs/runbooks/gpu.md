# GPU troubleshooting

1. Run `nvidia-smi` and record GPU model, free/total VRAM and driver. If it fails, fix the host driver before debugging containers.
2. Check `docker info` and `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`. If the host works but the container fails, inspect the NVIDIA Container Toolkit and runtime configuration.
3. Check `docker compose logs vllm` for model access, unsupported GPU architecture, driver/CUDA incompatibility, or out-of-memory errors. Do not copy confidential prompts into incident reports.
4. If OOM occurs, stop competing GPU processes, select a smaller model or lower `DOCINFER_CONTEXT`, `MAX_NUM_SEQS` and `GPU_MEMORY_UTILIZATION` with appropriate trade-offs. Restart and check `/ready`; do not automatically retry OOM.
5. For slow throughput, compare vLLM waiting/running requests, token lengths, GPU active time, VRAM allocation and CPU utilization. High VRAM usage alone does not indicate high GPU compute utilization or memory bandwidth saturation.

Profiles are starting points for 16 or 24 GB devices, not a claim of compatibility. Record exact hardware and validate capacity with the selected model and version.

## Native, no Docker

On a compatible existing Linux CUDA host, run `bash scripts/native_gpu_validation.sh`. To test an already running vLLM instance as well, set `VLLM_URL` and `DOCINFER_MODEL`. The script writes raw artifacts under the ignored `benchmarks/results/native-gpu` directory. Check `vllm-benchmark.json` for streaming first-content timing and `vllm-metrics.txt` for version-specific KV cache metrics; check `nvidia-smi.txt` for the hardware snapshot. When vLLM is configured, the script also samples GPU utilization and VRAM at one-second intervals during the benchmark; a short run may yield few samples. A successful health check alone does not establish inference success. No GPU execution has been verified on the development machine.
The GPU samples in this script are from the machine running the script. If vLLM is remote, run the sampler on its GPU host to measure the inference device.
