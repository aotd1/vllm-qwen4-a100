# Rejected sm80 experiments

These candidates are retained for review, **not enabled by the server recipe**. No KV-format patch is included.

- `qsa-rows12.patch`: against the pinned installed `vllm/models/qwen4_exp/nvidia/ops/qsa.py`. Only sm80, BF16, non-prefill, 12 query rows and two KV heads select N32 / one warp / up to 16 splits. The isolated kernel improved 36.81 to 30.35 us, but the varied-task end-to-end screen's geometric mean fell to 0.957x. Rejected for deployment.
- `hyperconnection.patch` plus `hc_fused_sm80.py`: experimental port derived from [lvb-s/vllm-qwen4-sm75](https://github.com/lvb-s/vllm-qwen4-sm75), commit `80edc7087f1f01053eebf2d4f04f3679b1ed9898`. The class change gates exact sm80/BF16, at most four rows, compatible norm/linear modules and supported tensor inputs. Unsupported tuples keep the upstream fallback. The kernel adds BF16 rounding before SiLU and sigmoid, unlike the source FP16 experiment. FP32 atomic summation is nondeterministic. Numerical microchecks passed the stated RMS tolerance, but one-row calls slowed and most other shapes did not improve. It was never installed in the serving model.

See the [kernel results](../../results/2026-12-08-tuning-stage1) and [end-to-end selector screen](../../results/2026-12-08-tuning-stage2/summary.json). The HC port has no end-to-end model validation. Microsecond timings are not model tok/s.

The diffs target the exact pinned source, not arbitrary vLLM releases. `provenance.json` records preimage and tested replacement hashes. HC code and upstream changes are Apache-2.0; original SPDX notices are retained, and attribution is also in the repository NOTICE. Review the source and ownership-scoped runtime protection before conducting any new experiment; this directory has no automatic installation path.
