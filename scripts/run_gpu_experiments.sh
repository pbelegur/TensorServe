#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p benchmarks/results
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="benchmarks/results/$stamp"
mkdir "$out"
nvidia-smi -q > "$out/nvidia-smi.txt"
docker compose version > "$out/docker-compose.txt"
docker run --rm --gpus all -v "$PWD:/work" -w /work nvidia/cuda:12.4.1-devel-ubuntu22.04 bash -c 'nvcc -O3 -std=c++17 cuda/src/matmul.cu -o /tmp/docinfer-matmul && for n in 128 256 512 1024; do /tmp/docinfer-matmul "$n" "$n" "$n"; done && /tmp/docinfer-matmul 127 131 129' | tee "$out/cuda.txt"
python benchmarks/load_test.py --url "${GATEWAY_URL:-http://127.0.0.1:8000}" --api-key "${DOCINFER_API_KEY:-}" --requests 100 --concurrency 4 > "$out/gateway.json"
echo "Raw outputs: $out"
