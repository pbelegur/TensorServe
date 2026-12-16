# TensorServe architecture and GPU notes

The gateway handles HTTP and document preparation on the CPU, then sends OpenAI-compatible chat requests to vLLM. vLLM performs tokenization and scheduling on the CPU and runs model operations on the GPU. Prefill processes input tokens; decode repeatedly generates output tokens. Continuous batching can admit new requests as others complete; it can raise throughput at concurrency while queueing or contention can increase individual latency.

The KV cache stores attention keys and values for prior tokens. Paged allocation manages cache in blocks and can reduce fragmentation; exact sharing, preemption and scheduling depend on vLLM version and configuration. Prefix caching may reuse eligible blocks, while chunked prefill can split long prefills. Both must be measured with the actual model and traffic. GPU compute utilization, allocated VRAM, and memory bandwidth utilization are distinct measurements.

The standalone CUDA example computes one output per thread. The tiled variant cooperatively loads matrix blocks into shared memory and synchronizes between reuse steps. It does not integrate with vLLM. The supplied T4 artifacts include CUDA correctness and timing evidence; this does not validate a vLLM integration.

```mermaid
sequenceDiagram
    participant Client
    participant Gateway
    participant vLLM
    participant GPU
    Client->>Gateway: document request
    Gateway->>Gateway: bounded admission and deadline
    Gateway->>vLLM: tokenize rendered chat prompt
    vLLM-->>Gateway: token count
    Gateway->>vLLM: completion for each chunk
    vLLM->>GPU: prefill and decode
    GPU-->>vLLM: generated tokens
    vLLM-->>Gateway: completion
    Gateway-->>Client: validated response
```

The GPU exporter collects NVML measurements independently; Prometheus scrapes the exporter, gateway and engine. Grafana visualizes scraped data. An unavailable exporter or engine leaves gaps rather than fabricated zeros.

## Console and Kubernetes

The browser uses the FastAPI gateway over the same origin. The gateway exports process-local admission state via `/v1/queue`; browser latency includes network and queueing. The gateway can report its own NVML devices, while remote vLLM metrics require scraping the engine or a GPU exporter on the GPU host. CPU-only Kubernetes uses the same gateway with mock responses. In the GPU configuration, the gateway Service forwards requests to a vLLM Service and its GPU-backed Deployment; the gateway HPA scales only gateway replicas.

```mermaid
flowchart LR
  Browser[Interactive console or API client] --> Gateway[FastAPI gateway: admission, document parsing and chunking]
  Gateway -->|mock| Placeholder[Placeholder response]
  Gateway -->|tokenize and chat completions| Engine[vLLM service]
  Engine -->|prefill, decode and KV cache| GPU[NVIDIA GPU]
  CUDA[Standalone CUDA benchmarks] -->|separate experiments| GPU
  Prometheus --> Gateway
  Prometheus --> Engine
  Exporter[NVML exporter] --> Prometheus
```
