# Complete selected-profile matrix: one through five independent 512k requests

Same pinned checkpoint/image and selected production settings: native FP8 main KV, BF16 indexer, PLE in pinned CPU RAM, MTP3/index sharing with NVFP4 draft-only head, APC, PR71919, decode graph request sizes 1/2/4/5, batch 8192/adaptive prefill, maximum length 524288 and five active slots. No model restart or configuration change was made to fill C2/C3.

Each request has 523264 input and 1024 forced output tokens. Bold is aggregate decode; parentheses are the median per-request rate. Cold means zero prefix reuse with APC enabled; warm repeats each independent request's own prefix. Aggregate decode subtracts first chunks and excludes TTFT, but can include stalls from other prompts still prefilling.

| Concurrent requests | Cold aggregate decode tok/s | Warm aggregate decode tok/s | TTFT: cold → warm |
|---:|---:|---:|---:|
| 1 | **299** (299) | **306** (306) | 53.76 → 0.29 s |
| 2 | **415** (229) | **501** (251) | 110.04 → 0.55 s |
| 3 | **530** (213) | **635** (213) | 166.72 → 0.72 s |
| 4 | **573** (200) | **773** (197) | 223.74 → 0.87 s |
| 5 | **622** (184) | **921** (190) | 276.57 → 1.07 s |

C1 has one cold/warm pair; C2/C3/C4/C5 have two each. C1/C4/C5 are retained from the earlier identical-profile capability runs; C2/C3 are the later supplemental measurements. The case JSON records each source explicitly. This is a sequential small-sample matrix, not a randomized comparison.

All 18 cases passed exact usage, observed running=C, a common overlapping decode interval, expected completion-counter deltas and zero preemptions. New C2/C3 cold/warm output hashes match in all 10 request pairs. Cooling to core <=55 C / HBM <=65 C precedes each case; those waits are excluded. New C2/C3 batches reached observed peaks of 70 C core / 79 C HBM, with all ECC counters zero and configured/enforced 190 W. The 80 C guard cutoff was retained. Per-cell temperatures, VRAM and ECC/power checks are in summary.json.

These are synthetic repeated-record prompts with very high MTP acceptance. They do not predict arbitrary coding/reasoning throughput or establish broad 512k quality. Earlier HBM 80 C stops remain part of the thermal history, and continuous load has not been qualified. Guards and configured/enforced 190 W stayed unchanged. The production qwen4 profile remains running.

[Raw clean case metrics](cases.json) · [Groups and health](summary.json) · [KV selection, memory and thermal history](../2026-12-08-kv-capability) · [Pinned recipe](../../recipes/provenance.json)
