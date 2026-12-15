# Interview guide

Two-minute explanation: DocInfer is an inference infrastructure prototype with a FastAPI document gateway, a mock backend for CPU development, and a configured vLLM GPU service. It limits admitted work and returns backpressure, applies request deadlines, and records request metrics without logging document content. The gateway counts complete chat prompts with the engine tokenizer before inference. A separate CUDA exercise compares naive and shared-memory tiled matrix multiplication; it is not part of vLLM. GPU execution and performance results still require validation on compatible hardware.

Questions for discussion:

1. Why separate the gateway from the engine?
2. What does the mock backend test, and what can it not establish?
3. Why reserve output tokens when chunking?
4. How does the chat template affect token count?
5. Why does tokenization need to match the serving model revision?
6. What happens when the gateway queue fills?
7. How does a semaphore differ from a queue?
8. Where does the request deadline apply?
9. What can be retried safely after an upstream failure?
10. Why should GPU out-of-memory responses not be retried automatically?
11. How does cancellation release admission capacity?
12. What happens if the inference server restarts during a request?
13. What is the difference between readiness and liveness?
14. Why avoid document IDs in metric labels?
15. How would you investigate rising queue depth?
16. What does GPU utilization measure, and what does it miss?
17. How do allocated and reserved PyTorch memory differ?
18. Why doesn't empty_cache free live tensors?
19. What is KV cache, and why does its size grow?
20. How does grouped-query attention change the KV estimate?
21. What extra memory does an engine need beyond the KV estimate?
22. How does continuous batching differ from fixed batching?
23. Why can throughput improve while latency worsens?
24. What are prefill and decode?
25. What is PagedAttention's role in managing cache blocks?
26. How does the tiled kernel reuse input data?
27. Why are both synchronization points needed in the tiled loop?
28. How are irregular matrix dimensions handled?
29. Why use CUDA events for kernel timing?
30. Why must transfer timing and kernel timing be reported separately?
31. How do you prevent fabricated performance claims?
32. What further hardening is needed for untrusted PDFs?
33. Why is prompt injection not solved solely by system instructions?
34. What would you verify before enabling a multi-GPU deployment?
