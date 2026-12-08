# Capability: five independent contexts up to 512k

Same pinned image/checkpoint and PR71919, PLE in pinned CPU RAM, BF16 indexer, MTP3 with NVFP4 draft-only head, APC enabled. Both arms use max length 524288, five active slots and graph request sizes 1/2/4/5. Capacity must be measured for this profile: the previous four-slot 256k pool is not interchangeable.

**FP8 passed five full 512k contexts:** two cold/warm pairs, exact usage, five active streams with common decode overlap, zero preemptions, five independent long retrieval facts and native text/tools/vision. Five concurrent auto-tool requests also passed the function-name and JSON city checks. This remains a limited quality screen.

For the long performance cells, input/output are **261120+1024** or **523264+1024** per request. Cold has zero reused tokens with APC enabled; warm reuses each request's own isolated prefix. Rates below are medians; aggregate intervals include overlap with other requests' prefill. They are not five times a median per-request rate. These repeated-record fixtures have unusually high MTP acceptance and do not represent arbitrary tasks.

| Main KV | Requests × total context | Batches per phase | Cold aggregate tok/s | Warm aggregate tok/s | Warm median/request tok/s | Cold TTFT s | Warm TTFT s |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | 5 × 256k | 2 | 624.1 | 1012.3 | 211.4 | 131.034 | 0.838 |
| BF16 | 1 × 512k | 1 | 317.1 | 324.6 | 324.6 | 55.389 | 0.285 |
| FP8 | 5 × 256k | 2 | 680.8 | 935.6 | 207.1 | 127.938 | 1.369 |
| FP8 | 1 × 512k | 1 | 299.1 | 306.0 | 306.0 | 53.759 | 0.285 |
| FP8 | 4 × 512k | 2 | 573.5 | 772.8 | 197.4 | 223.737 | 0.874 |
| FP8 | 5 × 512k | 2 | 622.4 | 921.5 | 190.3 | 276.571 | 1.070 |

Actual pool capacity: **1,479,795 tokens BF16** and **2,735,758 FP8**. Five complete 512k sequences require 2,621,440 tokens, leaving 114,318 token slots in this FP8 startup. This is not a promise of capacity under arbitrary different flags or multimodal batches. BF16 supports five full 256k or one 512k context here; five 512k do not fit.

FP8 five-by-512k performance batches peaked at **68 C core / 78 C HBM**, 77,381 MiB VRAM. All observed ECC counters remained zero, configured/enforced power stayed 190 W and no preemptions occurred. Native vision checks cover one image, not five concurrent maximum-size images.

## Thermal history and protocol limits

A prior second BF16 five-by-256k cold attempt was stopped at **HBM 80 C / core 69 C**. ECC/remapping were unchanged and no new Xid/AER was observed. It was a thermal stop, not an OOM or an FP8 failure. The user opened a window and explicitly authorized a restart after review; the original fault was archived and the same thresholds were retained. The resumed BF16 pair and later FP8 cases passed. Actual ambient temperature was not measured; a move to a +4 C balcony was not confirmed.

Every case waits for core <=55 C and HBM <=65 C before starting. Those pauses are recorded and excluded from TTFT/tokens per second. These are **cooled batches, not continuous-load qualification**. The earlier uncooled HBM80 stop is also still relevant. The configured 190 W cap is not an independently measured instantaneous physical-power ceiling.

The first BF16 pair predates the opened window, while its resumed pair and FP8 follow it. The comparison is sequential with changed cooling, not a randomized causal estimate of dtype alone. Two batches per long multi-request cell and one per single-512k cell are small samples.

Raw prompts, generated text, cache salts, host identities and infrastructure control files are excluded. [Per-case metrics](cases.json) · [Grouped results and validation](summary.json).
