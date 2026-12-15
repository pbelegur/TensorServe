#!/usr/bin/env bash
set -euo pipefail
# Run on an existing Linux NVIDIA host with Docker and NVIDIA Container Toolkit.
# This script never provisions a host, installs system packages, or runs destructive cleanup.
cd "$(dirname "$0")/.."
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi missing; install an NVIDIA driver first' >&2; exit 1; }
command -v docker >/dev/null || { echo 'Docker missing' >&2; exit 1; }
nvidia-smi
docker info >/dev/null
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
if [[ ! -f .env ]]; then cp .env.example .env; fi
echo 'Set DOCINFER_BACKEND=vllm and a unique DOCINFER_API_KEY in .env before starting.'
echo 'Then: docker compose --profile gpu --profile observability up --build -d'
echo 'After /ready succeeds: python benchmarks/load_test.py --api-key "$DOCINFER_API_KEY" > results.json'
