# Inference unavailable or slow

Symptoms: `/ready` returns 503, gateway 502/504 rises, vLLM scrape fails, or waiting requests increase. Check `docker compose ps`, gateway and vLLM logs, `nvidia-smi`, and vLLM `/metrics` from the internal network. Avoid putting document contents or API keys in incident notes.

If the engine is unavailable, inspect model loading, model access, driver/runtime compatibility, container GPU access and memory. Restore the service after resolving the cause; do not retry GPU OOMs automatically. If queues grow, compare arrival rate, sequence length and GPU memory; reduce load or context/concurrency limits and validate recovery. Record actual timings and configuration before changing a parameter.

## Kubernetes and admission

Inspect `kubectl get pods,hpa` and `kubectl describe pod` for scheduling, image, GPU device plugin and probe failures; inspect gateway and vLLM logs without recording document content. Use `kubectl port-forward service/docinfer-gateway 8000:8000` and check `/ready` and `/v1/queue` (include `X-API-Key` if configured). Queue values are per process and do not aggregate across HPA replicas. A 429 indicates that process reached its admission capacity; reduce offered load and check whether active and waiting counts return to zero. Readiness failure in vLLM mode can make gateway endpoints unavailable through the Service while the engine recovers. The HPA needs metrics-server and adds gateway replicas, not GPU capacity. These configurations have not yet been deployed or load-tested on a cluster.
