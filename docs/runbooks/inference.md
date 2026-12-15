# Inference unavailable or slow

Symptoms: `/ready` returns 503, gateway 502/504 rises, vLLM scrape fails, or waiting requests increase. Check `docker compose ps`, gateway and vLLM logs, `nvidia-smi`, and vLLM `/metrics` from the internal network. Avoid putting document contents or API keys in incident notes.

If the engine is unavailable, inspect model loading, model access, driver/runtime compatibility, container GPU access and memory. Restore the service after resolving the cause; do not retry GPU OOMs automatically. If queues grow, compare arrival rate, sequence length and GPU memory; reduce load or context/concurrency limits and validate recovery. Record actual timings and configuration before changing a parameter.
