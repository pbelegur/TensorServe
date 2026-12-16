#!/usr/bin/env bash
# Run on an existing CUDA machine or Colab runtime. No resources are provisioned.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-benchmarks/results/native-gpu}"
mkdir -p "$out"
command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU/driver unavailable' >&2; exit 1; }
command -v nvcc >/dev/null || { echo 'CUDA toolkit (nvcc) unavailable' >&2; exit 1; }
nvidia-smi > "$out/nvidia-smi.txt"
nvcc --version > "$out/nvcc.txt"
cmake -S cuda -B build/native-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build/native-cuda --config Release -j 2
ctest --test-dir build/native-cuda --output-on-failure | tee "$out/ctest.txt"
build/native-cuda/matmul 127 131 129 --tile 16 --memory both --warmup 2 --iterations 10 --json "$out/matmul.json" --csv "$out/matmul.csv"
build/native-cuda/streams 257 131 129 32 4 | tee "$out/streams.json"
if [[ -n "${VLLM_URL:-}" ]]; then
  : "${DOCINFER_MODEL:?Set DOCINFER_MODEL to the model served by VLLM_URL}"
  curl --fail --silent --show-error "${VLLM_URL%/}/health" > "$out/vllm-health.txt"
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 1 > "$out/gpu-samples.csv" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  python benchmarks/inference_benchmark.py --url "${VLLM_URL%/}" --model "$DOCINFER_MODEL" --requests 10 --concurrency 2 > "$out/vllm-benchmark.json"
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  trap - EXIT
  python -c 'import json,sys; d=json.load(open(sys.argv[1])); r=d["requests"]; sys.exit(0 if r and all(x.get("status")=="ok" and x.get("content_events",0)>0 for x in r) else 1)' "$out/vllm-benchmark.json"
  curl --fail --silent --show-error "${VLLM_URL%/}/metrics" > "$out/vllm-metrics.txt"
else
  echo 'VLLM_URL not set: actual model inference was not tested.'
fi
