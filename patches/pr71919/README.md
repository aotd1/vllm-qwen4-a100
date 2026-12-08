# QSA MTP index-sharing padding fix

Local adoption of upstream [vLLM PR #71919](https://github.com/vllm-project/vllm/pull/71919), head `763c10a9b3ff2ba8ce1f3947382aa6e6005ec77b`, on the exact pinned base image. This PR was open at review time; these results are local validation, not upstream approval.

The patch initializes/materializes top-k scratch buffers to `-1` and masks cached positions to `-1` when the logical row is CUDA-graph padding during MTP `skip_topk`. Active rows retain their compacted step-zero positions. No KV dtype, model weight or attention-kernel launch table changes.

`upstream.patch` applied to our pinned files with zero fuzz and no offsets. `sources/` contains the resulting three runtime files, retaining the upstream Apache-2.0 SPDX notices. `manifest.json` records exact preimage and patched SHA-256 values. The Dockerfile checks both sides and copies only those three files. The existing server CLI argument list is unchanged.

## Validation

- Two upstream regressions fail on stock and pass with the patch. The CPU adaptation changes only the second test's materialization target to CPU; no pytest package was installed. A minimal `unittest.mock` shim supplies the sole MonkeyPatch operation.
- The CUDA variant uses the original device choice and adds 28 captured `_run_qsa` boundary replays with live counts `3,4,3,1,3,4,3` repeated four times. Padding gets adversarial stale positive positions. Stock mismatches 20 padded cases; patched matches all 28, including active rows. **Attention is stubbed in this component probe.** Full inference is tested separately.
- Full serving A/B: eight varied 8k transition batches plus six 256k cold/warm batches per source, with the same fixed profile. Both pass real concurrency, overlapping decode, exact usage and zero-preemption checks. Three native-template 261,120-token retrieval requests at 10/65/90% depth pass on each source. Native tools and vision pass.
- All 20 long synthetic output hashes match across the source change. Short varied outputs differ across both same-source fresh boots (0/23 hash matches for stock and 0/23 for patched). A1/B1 and A2/B2 show different throughput ratios, so the varied timings do not isolate the patch's cost. No throughput improvement is claimed.
- Runtime protection stayed active at 190 W configured/enforced, core/HBM cutoffs 80 C, with cooling before each case. Earlier uncooled thermal limits still apply.

[Measured results and repeat controls](../../results/2026-12-08-qsa-padding-71919).

The serving deployment validated the files as read-only binds over the pinned upstream image. A source-copy recipe provides equivalent Python files; its separate build/serving validation state is recorded in `recipes/provenance.json`.

## Running the component probe

Use a separate guarded test workspace inside the pinned image. Copy its installed three files into `original/vllm/models/qwen4_exp/nvidia/`, clone that tree as `candidate/`, and apply `upstream.patch` to the candidate with `patch -p1 --fuzz=0`. Place `regression.py` and `upstream_tests.py` next to those trees. Their modules import model before QSA, matching the upstream test module's circular-import order.

```sh
python3 regression.py --flavor original --out original-cpu.json
python3 regression.py --flavor candidate --out candidate-cpu.json
```

For CUDA, reserve the GPU and run inside the externally guarded, owner-scoped container while inference is idle. Mount the actual guard-ready and stop-latch paths into it and add `--cuda --guard-ready "$GUARD_READY" --latched-stop "$GUARD_LATCH"`. The ready JSON uses the same real-monitor contract as the main benchmark client. The external guard must monitor throughout the process and be able to stop that container. The public wrapper additionally checks the guard at test boundaries; a static ready file provides no runtime protection. Keep the 120-second process alarm and an outer process/container timeout.

Stock expected failures are reported in JSON and return zero so both sides can be collected. The candidate exits unsuccessfully if any assertion fails. Setup/import/device errors remain actual command failures. Raw inference texts are excluded from the public result files; fixture hashes and metrics are retained.
