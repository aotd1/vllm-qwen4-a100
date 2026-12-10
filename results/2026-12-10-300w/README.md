# A100 at 300 W: selected FP8 KV / 512k matrix

Measured window: 2026-12-10T23:52:08+03:00 to 2026-12-11T00:16:12+03:00.

Same checkpoint, pinned vLLM image, source patches, FP8 main KV, BF16 indexer, CPU PLE, MTP3, APC, graphs 1/2/4/5 and batch 8192/adaptive as the 190 W selected profile. Cache capacity remains 2,735,758 token slots.

Each request: 523,264 input + 1,024 output tokens. C1 has one cold/warm pair; C2-C5 have two. All 18 cases passed exact usage, concurrency/overlap, cache and preemption checks.

Aggregate decode tok/s; median individual request in parentheses.

| Concurrent requests | Cold input, tok/s | Warm cache, tok/s | TTFT cold → warm |
|---:|---:|---:|---:|
| 1 | **319** (319) | **323** (323) | 38.64 → 0.28 s |
| 2 | **466** (253) | **538** (269) | 80.53 → 0.52 s |
| 3 | **598** (231) | **693** (233) | 117.27 → 0.57 s |
| 4 | **667** (222) | **860** (219) | 161.46 → 0.84 s |
| 5 | **743** (208) | **987** (210) | 198.92 → 0.84 s |

## Change against the published 190 W measurements

| Requests | Cold decode change | Warm decode change | Cold TTFT 190 → 300 W | Cold TTFT change |
|---:|---:|---:|---:|---:|
| 1 | +6.5% | +5.4% | 53.76 → 38.64 s | -28.1% |
| 2 | +12.2% | +7.4% | 110.04 → 80.53 s | -26.8% |
| 3 | +12.8% | +9.2% | 166.72 → 117.27 s | -29.7% |
| 4 | +16.3% | +11.3% | 223.74 → 161.46 s | -27.8% |
| 5 | +19.4% | +7.1% | 276.57 → 198.92 s | -28.1% |

Observed peak core/HBM: 70/77 C. ECC remained zero, limits remained 300 W; no preemptions. Before every case: six idle seconds and core ≤55 C / HBM ≤65 C. Cooling waits are excluded.

Cold/warm output hashes matched 28/29 request pairs; 57/58 outputs matched the corresponding 190 W fixtures. One warm C3 output in repeat 2 differed despite exact token usage. MTP acceptance stayed within 99.848–99.870%. These hash checks are recorded without treating them as a broad quality evaluation.

The C5 warm aggregate repeats were 1021.9 and 952.5 tok/s; the table reports their median, 987.2 tok/s. Small-sample timing variation remains visible.

The HTTP client came from repository commit `34d3b8d4c082516e3ac5870775d728ca843880d6`; only the health-summary key/check for 190 W was adapted to 300 W. The wrapper uses the existing backend without restarting or changing the serving profile. External runtime guards retained the 80 C core/HBM cutoffs and other health checks.

These are synthetic cooled batches with small sample counts and high MTP acceptance. The server was also moved to the balcony between runs, so this is an operational before/after comparison, not a randomized isolation of power alone. It does not establish continuous-load stability or arbitrary-task throughput.

[Raw cleaned cases](cases.json) · [Full comparison](summary.json) · [190 W baseline](../2026-12-08-fp8-512k-matrix/README.md)
