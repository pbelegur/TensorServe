# Operator-supplied benchmark evidence

The directories preserve the extracted archive files unchanged. Hashes identify the supplied ZIP bytes; archive names with `(1)` and `(2)` include the same CUDA files as the original, with additional environment/correctness and then PyTorch data. They should not be counted as separate CUDA runs. `(3)` is a separate export containing a short direct vLLM run and additional CUDA samples. The report in that export is historical and its pending statuses describe that export, not later validation.

| Archive | Directory | ZIP SHA-256 |
| --- | --- | --- |
| DocInfer_GPU_Results.zip | [original](gpu-results-original/) | `b0175b20f31007f7fb4268b533e06976dc1c8584fd95eaa25ba41607fc9a5b4c` |
| DocInfer_GPU_Results (1).zip | [1](gpu-results-1/) | `e1112e7ab50e8e274ba7a692f6a09b8e56d946825d1243de1181c36e953938d1` |
| DocInfer_GPU_Results (2).zip | [2](gpu-results-2/) | `92fd30d6c6fc5300d70746fc4848c30395be46063dee9eee25a97a2d5618f1ae` |
| DocInfer_GPU_results (3).zip | [3](gpu-results-3/) | `9c2456733e213b8f7bdfe6b9598134a63379b5180a279cbc6cd31f5e35085ff2` |

Origin labels and archive hashes are not independent verification. See the [performance report](../../docs/performance_report.md) for scope, limitations and outstanding validation.

The separately supplied [TensorServe_Load_Test.json](TensorServe_Load_Test.json) has SHA-256 `1f31c47c77f80a41ac960674c6776d7bcd9d65210012b0c72becda3f36868df1`. It contains eight trial summaries and 1,275 request records; execution context beyond those fields is operator-reported.

The supplied [extraction_accuracy.json](extraction_accuracy.json) has SHA-256 `261ce959222719e5df970b2509fc6c0312c3222b261bcea0cb7fafd3ba424b15`. Its dataset hash matches the repository's six-case extraction fixture; model revision, gateway commit and hardware are not recorded.
