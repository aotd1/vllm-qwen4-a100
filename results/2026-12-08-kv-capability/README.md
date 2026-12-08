# Capability and selected KV: five independent contexts up to 512k

**Selected serving profile: native FP8-e4m3 main KV, BF16 indexer KV, PLE in pinned CPU RAM, MTP3 with NVFP4 draft-only head, APC, PR71919, graph request sizes 1/2/4/5, batch 8192 and adaptive long prefill.** Maximum length is 524288 and maximum active sequences is 5. The static API ID remains qwen4. The selected settings survived a controlled restart, native checks, five concurrent short streams and authenticated public HTTPS catalog/chat; fresh client discovery reports 524288 context tokens. [Deployment proof](deployment.json).

Same pinned image/checkpoint and other tuning settings in both main-KV arms. Capacity is measured for this five-slot 512k profile; the previous four-slot 256k pool is not interchangeable. FP8 fits all five full contexts with margin. NVFP4 also fits and passes the checked quality fixtures, but loses the speed comparison.

For long performance cells, input/output are **261120+1024** or **523264+1024** per request. Thus 512k is the total input plus generation limit, not a 512k prompt plus unlimited output. Cold has zero reused tokens with APC enabled; warm reuses each request's own isolated prefix. Aggregate decode is measured after first content and can include stalls from other requests' prefill. Median/request and aggregate rates are different metrics.

| Main KV | Requests × total context | Batches per phase | Cold aggregate tok/s | Warm aggregate tok/s | Warm median/request tok/s | Cold TTFT s | Warm TTFT s |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | 5 × 256k | 2 | 624.1 | 1012.3 | 211.4 | 131.034 | 0.838 |
| BF16 | 1 × 512k | 1 | 317.1 | 324.6 | 324.6 | 55.389 | 0.285 |
| FP8 | 5 × 256k | 2 | 680.8 | 935.6 | 207.1 | 127.938 | 1.369 |
| FP8 | 1 × 512k | 1 | 299.1 | 306.0 | 306.0 | 53.759 | 0.285 |
| FP8 | 4 × 512k | 2 | 573.5 | 772.8 | 197.4 | 223.737 | 0.874 |
| FP8 | 5 × 512k | 2 | 622.4 | 921.5 | 190.3 | 276.571 | 1.070 |
| NVFP4 port | 5 × 512k | 1 | 486.4 | 817.5 | 172.0 | 490.098 | 1.450 |

| Main KV | Measured pool capacity, tokens | Five full 512k contexts | Long retrieval at five 512k |
|---|---:|---|---|
| BF16 | 1,479,795 | Does not fit | Not attempted |
| Native FP8 | 2,735,758 | Passed | 5/5 |
| Experimental NVFP4 port | 4,450,790 | Passed, one-pair speed screen | 5/5 |

Five complete 512k sequences require 2,621,440 token slots. FP8 leaves 114,318 slots in this startup. The same utilization target allocates similar VRAM pools; quantization increases token capacity rather than releasing the whole difference as free VRAM. Memory arithmetic alone is not a benchmark. Main K/V alone for five full contexts (ten target attention layers plus one MTP layer, two KV heads, D=256) costs 55 GiB BF16, 27.5 GiB FP8 or 15.46875 GiB packed NVFP4 including per-16 scales. BF16 indexer, GDN states/checkpoints, page padding, activations/runtime and graphs are additional costs.

FP8's five-by-512k qualification includes two cold/warm pairs, exact usage, actual five running streams with a common decode interval, zero preemptions, five independent exact retrieval facts at 10/35/50/65/90% depth, native text/tools/vision and five concurrent valid Moscow tool calls. NVFP4 passed the same retrieval/native checks and one cold/warm pair. Its warm aggregate is 11.3% lower and cold TTFT 77.2% higher than FP8; a second pair was reserved for a faster candidate and was not needed for this loser screen. Outputs match in all 10 first-pair FP8/NVFP4 hash comparisons. This is a sequential small-sample comparison, not a randomized significance study or a universal speed claim.

FP8 five-by-512k performance batches peaked at 68 C core / 78 C HBM and 77,381 MiB VRAM; NVFP4 at 66 C / 75 C and 76,661 MiB. All observed ECC counters remained zero, configured/enforced power stayed 190 W, and there were no OOMs or preemptions. Native vision checks cover one image, not five concurrent maximum-size images. Repeated-record MTP acceptance is about 99.87%; these synthetic rates must not be extrapolated to arbitrary coding/reasoning tasks.

The NVFP4 implementation audit passed 975 byte-exact stores, 1,010 attention references and 30 strict response checks. No codec/addressing/read defect was found in the tested paths. A previous single auto-tool miss remains recorded and did not reproduce; its cause is not established. The actual-model observer covered 8k prompts, not exhaustive 512k numerics. [Audit and experimental source details](../../experiments/nvfp4-sm80).

## Thermal history and protocol limits

A prior second BF16 five-by-256k cold attempt stopped at **HBM 80 C / core 69 C**. ECC/remapping were unchanged and no new Xid/AER was observed. This was a thermal stop, not OOM or an FP8 failure. The user opened a window and explicitly authorized a reviewed restart; the original fault was archived and the same thresholds retained. Resumed BF16 and later FP8/NVFP4 cases passed. Actual ambient temperature was not measured; a move to a +4 C balcony was not confirmed.

Every case waits for core <=55 C and HBM <=65 C. Pauses are recorded and excluded from TTFT/tokens per second. These are **cooled batches, not continuous-load qualification**. The earlier uncooled HBM 80 C stop is also still relevant. The configured 190 W cap is not an independently measured instantaneous physical-power ceiling.

The first BF16 pair predates the opened window; its resumed pair and FP8/NVFP4 follow it. Changed cooling and sequential execution limit causal inference. Two long batches per multi-request FP8 cell, one NVFP4 pair and one single 512k pair per dtype are small samples. The limited retrieval fixtures do not establish broad 512k quality, even though 512k lies within the checkpoint's declared 1,048,576 maximum position setting.

Prompts, generated text, salts, host identities and infrastructure control files are excluded. [Per-case metrics](cases.json) · [Grouped results](summary.json) · [Permanent-profile verification](deployment.json).
