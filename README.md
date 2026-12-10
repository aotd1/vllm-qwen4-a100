# Qwen4 on A100: measured vLLM tuning

Experiments with **Qwen/Qwen4-35B-A3B-FP8** on one GPU reporting **A100 80GB PCIe / sm80**, with **124 accessible SMs**, at a configured/enforced **190 W** limit, followed by a **300 W** repeat. This is an unusual board configuration, **not a stock reference-board A100 performance claim**.

Reported VBIOS: **92.00.A0.00.03**, read with `nvidia-smi` on 2026-12-08. This records the version string; compatibility of the firmware image with the physical PCB has not been established.

Inspired by [lvb-s/vllm-qwen4-sm75](https://github.com/lvb-s/vllm-qwen4-sm75). Turing patches are reviewed individually; this is not its Docker image retagged for Ampere.

## Repeat at 300 W (2026-12-10/11)

The selected FP8 KV / 512k matrix was repeated at a configured/enforced **300 W** limit on the same running profile. Warm aggregate decode increased **5.4–11.3%**; cold TTFT decreased **26.8–29.7%** against the published 190 W results. The server had also moved to a balcony between runs, so this is an operational before/after comparison rather than a randomized power-only A/B.

| Concurrent requests | Cold aggregate tok/s (median/request) | Warm aggregate tok/s (median/request) | TTFT: cold → warm |
|---:|---:|---:|---:|
| 1 | **319** (319) | **323** (323) | 38.64 → 0.28 s |
| 2 | **466** (253) | **538** (269) | 80.53 → 0.52 s |
| 3 | **598** (231) | **693** (233) | 117.27 → 0.57 s |
| 4 | **667** (222) | **860** (219) | 161.46 → 0.84 s |
| 5 | **743** (208) | **987** (210) | 198.92 → 0.84 s |

Input 523264 / output 1024, one cold/warm pair for C1 and two for C2-C5. All 18 cases passed. Peak core/HBM: **70/77 C**; ECC remained zero and the 80 C safety cutoffs stayed enabled. Synthetic cooled batches, not continuous-load or arbitrary-task qualification. [Full comparison, cleaned cases and protocol](results/2026-12-10-300w).

## Selected profile: FP8 KV, five independent 512k contexts

The default recipe now uses **native FP8-e4m3 main KV**, BF16 indexer, PLE in pinned CPU RAM, MTP3 with an NVFP4 draft-only head, APC, PR71919, batch 8192/adaptive prefill and decode graphs 1/2/4/5. The target head stays BF16. Maximum active sequences: **5**; total context per request: **524288**, including generation. The static served ID is **qwen4**.

<!-- complete-fp8-512k-matrix -->

Complete selected-profile **512k** matrix; aggregate decode in bold, median/request in parentheses. Input 523264 / output 1024; cold zero hits, warm each own prefix. C1 has one pair, others two.

| Concurrent requests | Cold aggregate decode tok/s | Warm aggregate decode tok/s | TTFT: cold → warm |
|---:|---:|---:|---:|
| 1 | **299** (299) | **306** (306) | 53.76 → 0.29 s |
| 2 | **415** (229) | **501** (251) | 110.04 → 0.55 s |
| 3 | **530** (213) | **635** (213) | 166.72 → 0.72 s |
| 4 | **573** (200) | **773** (197) | 223.74 → 0.87 s |
| 5 | **622** (184) | **921** (190) | 276.57 → 1.07 s |

[Complete matrix, case provenance and health](results/2026-12-08-fp8-512k-matrix). Synthetic cooled batches; no continuous-load qualification.

<!-- /complete-fp8-512k-matrix -->

| Main KV | Measured pool, tokens | 5×256k warm aggregate tok/s | 5×512k warm aggregate tok/s | 5×512k warm median/request tok/s | 5×512k cold TTFT s |
|---|---:|---:|---:|---:|---:|
| BF16 | 1,479,795 | 1,012.3 | Does not fit | — | — |
| Native FP8 | 2,735,758 | 935.6 | **921.5** | **190.3** | **276.6** |
| Experimental NVFP4 port | 4,450,790 | Not measured | 817.5 | 172.0 | 490.1 |

Both FP8 and NVFP4 passed five independent 512k retrieval facts 5/5, native text/tools/vision and five valid concurrent auto-tool calls. FP8 has higher measured warm decode and lower cold TTFT, so it was selected; extra NVFP4 capacity does not benefit the requested five slots. FP8 has two cold/warm pairs, NVFP4 one slower-candidate pair. All 10 first-pair output hashes match. [Complete cold/warm table, per-case results and deployment proof](results/2026-12-08-kv-capability).

The selected permanent profile survived a controlled restart: capacity 2,735,758, native checks, five simultaneous short decode streams, public HTTPS catalog/chat, fresh client context 524288, protected runtime and auxiliary services verified. KV is GPU-resident; PLE remains in CPU RAM.

These are **synthetic cooled batches with 1,024 output tokens**, high MTP acceptance (~99.87%) and no continuous-load or broad-quality guarantee. A previous repeated-load HBM 80 C stop remains relevant; thresholds were retained after an explicitly authorized window-open restart. See the thermal history below and in the result artifact.

NVFP4's implementation audit passed 975 byte-exact actual-model stores, 1,010 attention references and 30 strict response checks. The initial single auto-tool miss did not reproduce; its cause is not established. No codec/addressing/read defect was found in tested paths; that is not exhaustive 512k numerical proof. [Experimental port and audit](experiments/nvfp4-sm80).

## Earlier validated BF16 tuned profile

The final profile retains **BF16 main/indexer KV**, PLE in pinned CPU RAM, MTP3, APC and graphs 1/2/4. It adds the **native NVFP4 draft-only lm_head** and uses an **8192-token batch budget with adaptive long prefill**. The target head remains BF16. No HC or QSA selector tuning patch was adopted. PR71919 was retained later; the separate KV trials are reported below.

All 16 final cases passed, two fixture batches per cell: **261,888 input + 256 output tokens per request**, with 1/2/3/4 independent active sequences. Cold has zero reused cache tokens; warm reuses each request's own history, with 99.7067% cached tokens. APC stays enabled in both phases. [Per-case data and validation](results/2026-12-08-tuned-final).

| Concurrent requests | Cold aggregate tok/s | Warm aggregate tok/s | Cold median/request tok/s | Warm median/request tok/s | Cold TTFT s | Warm TTFT s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 282.3 | 299.6 | 282.3 | 299.6 | 25.803 | 0.206 |
| 2 | 294.2 | 468.9 | 192.9 | 235.4 | 52.197 | 0.423 |
| 3 | 294.5 | 609.0 | 215.5 | 205.4 | 79.350 | 0.480 |
| 4 | 254.5 | 721.8 | 192.8 | 192.3 | 108.064 | 0.597 |

**This is not a decode-speed win in every cell.** Relative to the earlier original baseline below, warm aggregate decode improved by 8.6% / 15.6% / 11.8% / 4.6%. Cold median E2E fell from 30.91 / 82.52 / 96.39 / 121.72 s to 26.71 / 53.57 / 80.53 / 109.36 s. These are combined-profile observations from small, sequential fixture batches, not a randomized significance study or an isolated causal estimate for one flag.

The larger prefill budget lets an early stream start while other long inputs still prefill, then stalls it during later prefill work. Consequently **cold aggregate decode is lower for 2/3/4 requests**, even though E2E is faster. For four cold requests, the common interval after all streams began decoding measured 787.7 tok/s, while the complete earliest-first to latest-last decode interval measured 254.5 tok/s. Both are reported; neither includes TTFT. They answer different questions.

Mixed load reproduced the tradeoff: an 8k/512-output answer already decoding when two 64k prompts arrived completed in **14.77 s vs 23.28 s** on baseline, but maximum received chunk gap rose **0.193 to 0.445 s** (p95 token-normalized chunk gap 0.136 to 0.219 s). Prefer a smaller budget if smooth streaming is more important than first-token or total completion latency.

Basic numeric tasks passed. Both profiles retrieved **4/4** exact registry values from independent 261,120-token prompts at 10/35/65/90% depth. Native tool and red-image smoke checks passed. These are small checks, not broad reasoning or multimodal quality validation. All eight cold/warm output-hash pairs matched. Synthetic MTP acceptance was **99.48%**, so the long-context throughput should not be extrapolated to arbitrary tasks; see the varied-task screens below.

Final observed peaks: **68 C core / 77 C HBM**, 76,787 MiB VRAM, zero ECC changes and preemptions. All cells observed the required active count and overlapping decode. Startup capacity was 1,410,255 tokens, above four complete sequences plus block margin. Cooling/idle waits totalled 346.3 s and are excluded from the timings. This remains a **cooled-batch qualification**, with the earlier uncooled HBM 80 C stop still relevant.

The profile and NVMe checkpoint binding survived a controlled model-service restart; the served API ID remains `qwen4`. The production model, gateway, runtime protection and auxiliary services remain running.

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

The graph3-only change did not establish a repeatable gain. The draft-only NVFP4 head improved the geometric mean of the four aggregate rates by **11.1% versus baseline** in this screen; the target head and BF16 KV stayed unchanged. The drafter uses Marlin W4A16, not native FP4 compute. KV capacity remained 1,475,299 tokens (5.63 x 262,144), and the selected final profile subsequently passed the full matrix above.

The ported scalar-FMA HC fusion passed the random-weight numerical checks but was **rejected for deployment**: one-row HC calls slowed from 20.40 to 24.31 us, two-row calls improved 21.66 to 20.18 us, and 3/4-row cases were effectively unchanged. These are per-HC-call microseconds, not model tok/s.

QSA sweep: the best tested 12-row configuration improved an isolated kernel from 36.81 to 30.35 us (~1.21x); the 16-row case improved only ~1.01x. Thus the suspected 16-row launch-table cliff was **not** a large A100 bottleneck in this microbenchmark. End-to-end tests are required before adopting any selector change. The initial QSA attempt failed input validation (int32 positions); the corrected run used the required int64 positions. No KV quantization patch was applied.

[Full screening and kernel results](results/2026-12-08-tuning-stage1).

## Depth and selector follow-up screen

The same fixture batches were repeated with the NVFP4 draft-only head. Rates below are aggregate decode tok/s; this remains a screening sample. Raw acceptance and per-request timing are in the [JSON](results/2026-12-08-tuning-stage2/summary.json).

| Configuration | 1 req | 2 req | 3 req | 4 req | Geomean vs first row |
|---|---:|---:|---:|---:|---:|
| MTP3, graphs 1/2/3/4 | 208.2 | 326.8 | 430.9 | 571.1 | 1.000x |
| MTP3, graphs 1/2/3/4, QSA12 candidate | 213.5 | 307.5 | 413.0 | 518.4 | 0.957x |
| MTP3, graphs 1/2/4 | 208.9 | 322.6 | 443.7 | 528.0 | 0.985x |
| MTP2, graphs 1/2/3/4 | 209.9 | 310.9 | 420.6 | 505.6 | 0.954x |
| MTP1, graphs 1/2/3/4 | 186.7 | 303.9 | 406.8 | 472.6 | 0.898x |

The QSA selector candidate and shallower MTP did not improve this screen. The original 1/2/4 grid was retained conservatively: its geometric mean is within 2% of the 1/2/3/4 reference. Individual fixture rates vary, including the 4-request cell, so this is not evidence that every cell improves. The final long-context and quality checks are reported above.

## Prefill budget screen (64k, candidate only)

NVFP4 draft-only head, MTP3, original graph grid 1/2/4. 65,536 input + 128 output tokens, cold independent prompts. One fixture batch at concurrency 1/2 and two at concurrency 4; cooling before each case. This is a small screen, not a significance test. [Full metrics](results/2026-12-08-tuning-stage3/summary.json).

| Batch budget / adaptive long prefill | TTFT 1 req s | TTFT 2 req s | TTFT 4 req s | 4 req E2E s | 4 req aggregate decode tok/s | 4 req p95 normalized chunk gap ms |
|---|---:|---:|---:|---:|---:|---:|
| 2048 / off | 7.99 | 21.67 | 27.76 | 28.30 | 620.6 | 5.58 |
| 2048 / on | 7.57 | 15.80 | 27.78 | 28.36 | 618.8 | 5.54 |
| 4096 / on | 6.16 | 12.96 | 26.19 | 26.79 | 538.5 | 5.59 |
| 8192 / on | 5.84 | 11.70 | 24.82 | 25.39 | 186.4 | 47.14 |

A larger prefill budget brings the first answer earlier and reduces this batch's E2E time. It can also stall an early decode stream while other requests still prefill. The aggregate interval therefore grows even when most individual decode windows remain fast. Median per-request decode at concurrency 4 was 236.0 / 240.5 / 237.4 / 225.5 tok/s, respectively; that median hides the worst affected stream. The chunk-gap figures normalize each received chunk's delay by its token increment; they are client observations, not GPU token timestamps.

The 8192 profile retained capacity for 1,410,255 tokens, above four full 262,144-token sequences plus block margin. The later mixed-load, quality and 1/2/3/4 x 256k checks completed successfully and are reported above, including the streaming-smoothness tradeoff. The screen alone was not used to qualify production.

The screen in this section predates the separate KV experiments; no NVFP4 KV throughput result is inferred from it. HC fusion and the QSA selector candidate have not been adopted; their [rejected source experiments](experiments/rejected-sm80) are retained for review. No native FP4/FP8 Tensor Core acceleration is assumed for A100; weight compression uses supported weight-only kernels.

## QSA padding correctness fix (PR71919)

[PR71919](https://github.com/vllm-project/vllm/pull/71919), pinned at `763c10a9b3ff2ba8ce1f3947382aa6e6005ec77b`, is now retained in the serving profile. It masks padded QSA scratch rows when MTP index sharing reuses indices; three requests are padded to a four-request decode graph. No KV quantization is part of this fix.

Two upstream regression checks fail on stock sources and pass with the fix. A captured-boundary probe with stubbed attention passes all 28 replay patterns after the fix; stock fails the 20 patterns containing padded rows. This probe validates padding, not full attention numerics.

End-to-end: 44 cooled performance batches across two fresh processes per arm; exact usage, real concurrency/decode overlap and zero preemptions. Long retrieval is 3/3 for each arm; basic numeric, tools and vision checks pass. Long synthetic outputs match in 20/20 pairs. Short varied outputs differ even between two stock boots (0/23 identical), so short throughput differences are confounded by output/MTP acceptance variation. The cause of this variation is not established.

| Four independent 256k contexts | Stock | Fixed |
|---|---:|---:|
| Cold aggregate decode tok/s | 256.5 | 252.7 |
| Warm aggregate decode tok/s | 735.4 | 735.4 |
| Cold median TTFT s | 108.296 | 107.910 |
| Warm median TTFT s | 0.600 | 0.585 |

No speed gain is established. Capacity remains 1,410,255 tokens. Recorded arm maxima were core/HBM 67/76 C and 68/76 C, with unchanged ECC counters. Cooling pauses are excluded from timing; this remains a cooled-batch result. The fix survived a controlled permanent-profile restart and tools/vision smoke checks.

[Sources and portable regression probe](patches/pr71919) · [Measurements and repeat-boot controls](results/2026-12-08-qsa-padding-71919)

## Main-KV quantization trial: BF16 vs FP8

Fresh comparison with PR71919 retained in both arms. Only the main-KV dtype setting changed; PLE stayed in pinned CPU RAM and the indexer stayed BF16. Native FP8 also quantizes Q and uses a different prepare/decode path on sm80. This is storage plus software conversion, without native FP8 Tensor Cores.

| Metric | BF16 main KV | FP8 main KV |
|---|---:|---:|
| Reported GPU cache capacity, tokens | 1,410,255 | 2,492,163 |
| 1 x 256k warm aggregate decode, tok/s | 300.2 | 284.2 |
| 4 x 256k warm aggregate decode, tok/s | 725.0 | 703.0 |
| 4 x 256k warm median/request decode, tok/s | 191.6 | 178.7 |
| 4 x 256k cold median TTFT, s | 107.23 | 104.41 |
| 4 x 256k cold median E2E, s | 108.82 | 105.77 |

FP8 increases measured capacity **1.77x**, while warm aggregate decode falls 5.3% for one request and 3.0% for four. Cold four-request aggregate decode was 251.5 vs 329.0 tok/s, but that interval includes stalls while other requests prefill; it does not establish a 31% improvement in decode compute. End-to-end cold latency improved about 2.8% in this sample.

32 performance batches passed: eight varied 8k and eight long cold/warm cases per arm. Long cells above use two batches each, 261,888 input + 256 output tokens. Cold reused zero tokens; warm reused 99.7067% of each request's own independent prefix. Both arms observed four running requests with common decode overlap and zero preemptions. Synthetic long outputs matched in 20/20 pairs; long retrieval was 3/3 per arm, and numeric/tools/vision checks passed. Checkpoint K/V scale tensors were absent, so native FP8 used unit scales rather than a calibrated cache. Repeated-record MTP acceptance was about 99.5%, which is not representative of arbitrary tasks.

At the same 0.94 utilization target, both arms allocate a similar VRAM pool; the benefit is cache capacity, not released peak VRAM. Raw main K/V for four full contexts, including ten target attention layers and one MTP layer, is 22 GiB BF16 vs 11 GiB FP8. Indexer caches, GDN state/checkpoints, page padding, runtime and graphs remain additional costs. Max active sequences stayed four despite the larger pool.

Measured arm maxima: core/HBM 68/77 C and 69/78 C; ECC unchanged at zero, configured/enforced power limit 190 W. Cooling pauses were excluded. This earlier four-slot 256k comparison preceded the selected five-slot 512k FP8 profile above. The experimental NVFP4 port and its completed audit/speed screen are now documented separately.

[Complete FP8 comparison and cleaned case metrics](results/2026-12-08-kv)

## Reproducibility

The repository includes HTTP-only clients and a thin server recipe pinned to the measured image. The recipe now records the **validated tuned profile**; `recipes/baseline-args.json` preserves the original argument list for comparison. It is not a new patched vLLM release. No model weights, private endpoints, credentials, hardware UUIDs or infrastructure control files are included.

See [the reproduction guide](docs/reproduce.md) for the exact commands, external runtime-guard contract, metrics and limitations. The portable clients passed live 8k/64-output cold/warm and varied-task smoke checks against the guarded server; Compose configuration was validated. The thin recipe image was subsequently built offline with PR71919 source hashes checked before and after copying. Production uses identical tested source files via read-only mounts; GPU serving from the built thin image has not been independently tested.

## License and attribution

Apache-2.0 for code added here. Third-party patches retain their original copyright/license notices; model weights have their own upstream license. See [NOTICE](NOTICE). No model weights are distributed.
