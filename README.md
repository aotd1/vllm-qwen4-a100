# Qwen4 on A100: measured vLLM tuning

Experiments with **Qwen/Qwen4-35B-A3B-FP8** on one GPU reporting **A100 80GB PCIe / sm80**, with **124 accessible SMs**, at a configured/enforced **190 W** limit. This is an unusual board configuration, **not a stock reference-board A100 performance claim**.

Inspired by [lvb-s/vllm-qwen4-sm75](https://github.com/lvb-s/vllm-qwen4-sm75). Turing patches are reviewed individually; this is not its Docker image retagged for Ampere.

## Measured baseline: four independent 256k contexts

Two repetitions per cell, 261,888 input + 256 output tokens **per request**. FP8 checkpoint, PLE table in CPU RAM, BF16 main/indexer KV, MTP K=3, prefix caching enabled, FULL_DECODE_ONLY graphs for request sizes 1/2/4. Vision remains enabled, but these requests are text-only.

| Concurrent requests | Cold aggregate tok/s | Warm aggregate tok/s | Cold median/request tok/s | Warm median/request tok/s | Cold TTFT s | Warm TTFT s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 268.9 | 276.0 | 268.9 | 276.0 | 29.961 | 0.202 |
| 2 | 369.8 | 405.5 | 212.8 | 223.4 | 81.310 | 0.443 |
| 3 | 501.1 | 544.9 | 198.7 | 201.5 | 95.107 | 0.563 |
| 4 | 615.5 | 690.1 | 187.2 | 187.8 | 120.326 | 0.625 |

**Cold means zero reused cache tokens, not APC disabled.** Independent random `cache_salt` values isolate each request; warm repeats reuse their own prompt and salt. Warm cached fraction: 99.7067%. No shared-prefix saving is assumed.

Aggregate decode is total generated tokens after each first chunk divided by the interval from the earliest first chunk to latest last chunk. Per-request figures are medians of individual decode rates, so multiplying a median by concurrency need not equal the aggregate. TTFT is excluded from decode speed; full E2E timings and per-case results are in [results](results/2026-12-08-baseline).

These are **synthetic repeated-record prompts**, with **99.47% MTP token acceptance**. They do not establish equivalent throughput on arbitrary coding, reasoning or multilingual tasks. A previous varied-task 8k check had lower MTP acceptance (~66%); future tuning must include varied inputs.

## Thermal and validation limits

All 16 final cases completed with exact token usage, simultaneous active sequences and overlapping decode; no preemptions, backend OOM/error or ECC changes. Peak core/HBM: 70/78 C. Before each case, the benchmark waited for core <=55 C and HBM <=65 C; 432.6 seconds of cooling/idle are excluded from request timings.

**This is a cooled-batch result, not a continuous-load qualification.** An earlier uncooled repeated long-context run was stopped by the guard at HBM 80 C. Temperature/ECC/host-cooling guards stay enabled. The configured 190 W limit is not an independently measured instantaneous electrical ceiling; NVML instant-power readings showed outliers.

## Checkpoint storage

The checkpoint was copied from HDD to NVMe: all 55 files (60,201,793,197 bytes) were SHA-256 verified against the source. Copy plus verification took 173.2 s. A subsequent weight load took 74.9 s, compared with one earlier HDD load of 517.9 s. **Filesystem cache states were not controlled**, so this is an operational observation, not a disk-only speedup benchmark. Subsequent ablations all use NVMe. [Details](results/2026-12-08-storage/migration.json).

## Tuning queue (not yet measured)

1. Capture an explicit graph for 3 requests: compare 1/2/4 versus 1/2/3/4.
2. NVFP4 **draft-only** `lm_head` copy; keep target head and BF16 KV unchanged.
3. Tune QSA split-K for sm80, head dimension 256, two KV heads and the real MTP verify shapes.
4. Tune prefill token budget 2048 / 4096 / 8192 with memory/fairness checks.
5. Profile and, if worthwhile, port small-batch hyper-connection fusion to BF16/sm80.

NVFP4 KV patches are **deferred**. No native FP4/FP8 Tensor Core acceleration is assumed for A100; weight compression uses supported weight-only kernels.

Results will distinguish baseline, individual changes, combined settings, quality checks and failed experiments. No unmeasured speedup is presented as a result.

## Reproducibility and scope

Exact image/checkpoint versions, method and per-case metrics are in the JSON artifacts. This initial publication contains measured data and the experiment plan; portable runners and validated patches will be added as they are prepared. No model weights, private endpoints, credentials, hardware UUIDs or infrastructure control files are included.

## License and attribution

Apache-2.0 for code added here. Third-party patches retain their original copyright/license notices; model weights have their own upstream license. See [NOTICE](NOTICE). No model weights are distributed.
