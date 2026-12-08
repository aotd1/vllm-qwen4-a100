# Experimental sm80 NVFP4 main-KV reader

Pinned vLLM image and **PR71919 are prerequisites**; see `manifest.json`. This experiment retains BF16 model activations, BF16 indexer KV, the CPU PLE table and the existing MTP/APC settings. It is not the repository's default serving profile.

The native reader in the pinned image rejects sm80. This prototype stores two E2M1 values per byte plus one E4M3 scale per sixteen values (144 bytes per K or V head at D=256). It uses software byte decoding into BF16 and BF16 Tensor Core dots with FP32 accumulation. **There is no native FP4 compute on A100.** Dynamic block scales do not establish model-quality calibration or NVFP4 training.

The owner preserves the current compressed-block selection, causal open tail, MTP padding fix and output/gate rounding. Hybrid page alignment is sized from the packed QSA owner rather than its BF16 indexer. The custom path is restricted to sm80, D=256 and BF16, with no HiSparse support. Native paths for other architectures remain unchanged.

## Validation state

- Scalar E4M3 RNE encoder: all finite codes and neighboring midpoint ULPs, 505 fixtures passed.
- V1 numerical probe: 21 cases passed, including byte-exact packed storage, invalid slots, paged sparse attention, causal tails, inert padding and CUDA graph replays. Its inherited BF16 launch table was very slow: a 16-row small-cache attention call measured 315.9 us vs 26.17 us for BF16. Initial model loading was deliberately interrupted before timed requests to investigate.
- Selector screen: 48 configurations over one 262,144-token cache and MTP-shared selections. This is **not four-context residency**. At 16 query rows, N32/one warp reported 916 spills and 1002.6 us; N16/four warps reported zero spills and 155.1 us. Those figures use a different cache fixture from the small probe.
- V2 retains stock split budgets but uses N16/four warps to avoid the observed register-spill cliff. All 29 numerical cases passed, including 256/1024-row single-pass prefill. Maximum relative RMS error versus stock attention over independently decoded quantized values was 0.000471. Error versus the original unquantized KV is a separate quantization cost, around 10% in the random fixtures.
- An additional 29 numerical cases with the native owner layout and noncontiguous V-QKV projection strides passed; maximum relative RMS remains 0.000471.
- The first full-model process started with capacity for 3,917,227 tokens under the four-slot 256k profile. Eight varied 8k batches, three long retrieval facts and basic arithmetic passed, but one auto-tool request produced text instead of a call. The planned long speed matrix stopped at that quality gate. This was not a CUDA/OOM failure and does not establish a general tools limitation.
- A separate actual-model audit passed 975 byte-exact stores, independent slot/address checks and 1,010 packed-vs-dequantized-BF16 attention checks (maximum relative RMS 0.001444). All 30 response checks passed: packed eager, same-process BF16 original/fake-quantized K/V A/B/A/B/A/B, and ordinary packed CUDA graphs. Checks include valid Moscow tool-call JSON and exact 391 arithmetic. The initial single tool miss did not reproduce; its cause is not established.
- The actual-model numerical observer covers prompts up to 8,192 tokens (maximum 8,200 decoded cached tokens), not an exhaustive 512k numerical proof. Separate paged kernel fixtures cover long positions. The five-by-512k full-model screen completed: capacity 4,450,790, retrieval 5/5 and native checks passed, warm aggregate 817.5 tok/s/median request 172.0 tok/s, cold TTFT 490.1 s. Native FP8 measured 921.5/190.3 tok/s and 276.6 s. NVFP4 received one cold/warm pair versus two for FP8 and was not selected; no model tok/s is inferred from microseconds.

[Micro results and selector evidence](../../results/2026-12-08-kv). These are guarded, cooled-batch experiments on a reported A100 with 124 accessible SMs and a configured 190 W limit; they do not establish continuous thermal stability.

## Applying to an isolated build

Build the repository's pinned PR71919 recipe first. In a separate image/build tree, copy this directory and run:

```sh
python3 apply_port.py --root /usr/local/lib/python3.14/dist-packages
```

The installer checks the three exact preimages, stages the patch with `--fuzz=0`, verifies all four resulting hashes and compiles their Python syntax before replacing files. A second run verifies the installed candidate hashes. It imports no CUDA/model packages. This installer was exercised against a copied pinned source tree; serving used the exact source payload as read-only mounts into the pinned upstream image. A separately built NVFP4 image has not been GPU-tested.

The experimental runtime options are `--kv-cache-dtype nvfp4` with `--attention-config '{"indexer_kv_dtype":"bf16"}'`; keep the other measured recipe settings fixed. Do not apply the source installer to a running production process.

For an isolated, idle container covered by a real external owner-scoped runtime guard, the portable numerical probe is:

```sh
python3 numerical_probe.py --kernel ./qsa_nvfp4_sm80.py --out ./probe.json \
  --guard-ready "$GUARD_READY" --latched-stop "$GUARD_LATCH"
```

Follow the [guard contract](../../docs/reproduce.md). This probe does not supply protection or manage production services. The numerical kernel payload was exercised by the private guarded harness; the public CLI adds the same guard-file contract and was syntax-checked separately.

Apache-2.0. Derived from the pinned vLLM QSA kernels and cache writer; the manual byte-codec approach was inspired by `lvb-s/vllm-qwen4-sm75` at `80edc7087f1f01053eebf2d4f04f3679b1ed9898`. The SM75 FP16 patch was not applied directly.
