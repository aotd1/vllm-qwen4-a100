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

## First measured tuning screen (varied tasks, 8k)

Fresh all-NVMe screen: 8,192 input + 512 output tokens, two fixed fixture batches at each concurrency, drawn from four tasks after repeated background records (the task order rotates between batches). Cold cache only; no shared-prefix reuse. This is a small screening sample, not final long-context validation.

| Configuration | 1 req tok/s | 2 req tok/s | 3 req tok/s | 4 req tok/s | MTP acceptance |
|---|---:|---:|---:|---:|---:|
| Baseline (graphs 1/2/4, MTP3) | 200.8 | 307.5 | 401.4 | 474.4 | 57.0% |
| Graphs 1/2/3/4, MTP3 | 190.7 | 317.0 | 396.8 | 474.5 | 54.4% |
| Graphs 1/2/3/4 + NVFP4 draft-only head, MTP3 | 234.1 | 321.7 | 460.6 | 516.9 | 57.8% |

The graph3-only change did not establish a repeatable gain. The draft-only NVFP4 head improved the geometric mean of the four aggregate rates by **11.1% versus baseline** in this screen; the target head and BF16 KV stayed unchanged. The drafter uses Marlin W4A16, not native FP4 compute. KV capacity remained 1,475,299 tokens (5.63 x 262,144), but final 4x256k validation is still pending.

The ported scalar-FMA HC fusion passed the random-weight numerical checks but was **rejected for deployment**: one-row HC calls slowed from 20.40 to 24.31 us, two-row calls improved 21.66 to 20.18 us, and 3/4-row cases were effectively unchanged. These are per-HC-call microseconds, not model tok/s.

QSA sweep: the best tested 12-row configuration improved an isolated kernel from 36.81 to 30.35 us (~1.21x); the 16-row case improved only ~1.01x. Thus the suspected 16-row launch-table cliff was **not** a large A100 bottleneck in this microbenchmark. End-to-end tests are required before adopting any selector change. The initial QSA attempt failed input validation (int32 positions); the corrected run used the required int64 positions. No KV quantization patch was applied.

[Full screening and kernel results](results/2026-12-08-tuning-stage1).

## Depth and selector follow-up screen

The same fixture batches were repeated with the NVFP4 draft-only head. Rates below are aggregate decode tok/s; this remains a screening sample. Raw acceptance and per-request timing are in the [JSON](results/2026-12-08-tuning-stage2/summary.json).

| Configuration | 1 req | 2 req | 3 req | 4 req | Geomean vs first row |
|---|---:|---:|---:|---:|---:|
| MTP3, graphs1/2/3/4 | 208.2 | 326.8 | 430.9 | 571.1 | 1.000x |
| MTP3, graphs1/2/3/4, QSA12 candidate | 213.5 | 307.5 | 413.0 | 518.4 | 0.957x |
| MTP3, graphs1/2/4 | 208.9 | 322.6 | 443.7 | 528.0 | 0.985x |
| MTP2, graphs1/2/3/4 | 209.9 | 310.9 | 420.6 | 505.6 | 0.954x |
| MTP1, graphs1/2/3/4 | 186.7 | 303.9 | 406.8 | 472.6 | 0.898x |

The QSA selector candidate and shallower MTP did not improve this screen. The original 1/2/4 grid was retained conservatively: its geometric mean is within 2% of the 1/2/3/4 reference. Individual fixture rates vary, including the 4-request cell, so this is not evidence that every cell improves. Final long-context and quality validation is still required.

## Remaining tuning queue

1. Confirm the NVFP4 draft-only head and compare MTP depth 1/2/3 on varied tasks.
2. End-to-end check of the small QSA selector candidate; keep BF16 KV unchanged.
3. Validate the selected combination on independent 256k contexts and quality fixtures.
4. Tune prefill token budget 2048 / 4096 / 8192 with memory/fairness checks.
5. Keep rejected experiments documented; do not deploy HC fusion based on a microbenchmark alone.

NVFP4 KV patches are **deferred**. No native FP4/FP8 Tensor Core acceleration is assumed for A100; weight compression uses supported weight-only kernels.

Results will distinguish baseline, individual changes, combined settings, quality checks and failed experiments. No unmeasured speedup is presented as a result.

## Reproducibility and scope

Exact image/checkpoint versions, method and per-case metrics are in the JSON artifacts. This initial publication contains measured data and the experiment plan; portable runners and validated patches will be added as they are prepared. No model weights, private endpoints, credentials, hardware UUIDs or infrastructure control files are included.

## License and attribution

Apache-2.0 for code added here. Third-party patches retain their original copyright/license notices; model weights have their own upstream license. See [NOTICE](NOTICE). No model weights are distributed.
