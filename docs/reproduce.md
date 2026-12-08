# Reproducing the measurements

This recipe targets the **exact pinned image**, checkpoint revision and sm80 GPU described in the result artifacts. vLLM's development CLI and model implementation can change. A different image is a new experiment.

The recorded board exposes 124 SMs and ran with a configured/enforced 190 W limit. These measurements do not establish stock A100 performance or continuous thermal stability. See the README's earlier HBM 80 C stop and power-telemetry caveats.

## Server recipe

Provide a verified local copy of `Qwen/Qwen4-35B-A3B-FP8`, revision `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`. Weights are not distributed here. The tested host had 160 GiB RAM; the PLE table uses pinned CPU RAM. Main and indexer KV remain BF16. The recipe enables one image up to the recorded pixel budget, although throughput fixtures are text-only.

1. Copy `.env.example` to `.env`. Set the reserved GPU UUID, existing checkpoint directory and existing writable runtime-cache directory. Keep credentials local.
2. Provide an **external, owner-scoped runtime guard** that monitors the server throughout CUDA execution and can stop its container on a fault. Our tests retained core/HBM 80 C cutoffs, ECC/remapping/Xid checks, cooling heartbeat checks, GPU ownership checks and the configured power limit. This repository does not distribute host-specific fan, firmware, power or service configuration.
3. Ensure the GPU is reserved and the new container is covered by that guard before launch. The recipe uses container name `qwen4-sm80-recipe` and label `qwen4.owner=operator`; adapt your own guard's ownership mapping accordingly.
4. Validate and launch the thin recipe with Docker Compose:

```sh
docker compose config --quiet
docker compose build
docker compose up -d
```

The server binds `127.0.0.1:8000` and serves the stable API ID `qwen4`. The container uses host networking and exposes only the selected GPU. It has no automatic restart policy. This is a launch recipe, not a deployment of our private production services. The thin image was subsequently built with network disabled and verified pre/post source hashes for PR71919. Production exercised these same three source files as read-only mounts into the pinned upstream image. GPU serving from the newly built thin image has not been separately tested. See [patch details](../patches/pr71919/README.md).

`recipes/server-args.json` is the final tuned CLI argument list. `recipes/baseline-args.json` preserves the original profile; select the desired list before building a comparison image and use a new benchmark output directory. `recipes/provenance.json` identifies the validation state. Extra arguments passed to `serve/launch.py` are appended to that list. Check the effective configuration rather than silently overriding the measured settings.

## HTTP benchmark clients

Both clients use the Python standard library. Run them on the GPU host with read access to `nvidia-smi` and the real external guard's status. They do not restart or stop the server. An external guard must remain active during every request; the client checks its health at case boundaries and while waiting for cooling.

The required guard-ready JSON has `{"healthy": true, "at": <Unix seconds>}` and must be refreshed more often than 15 seconds. The client refuses to run if the supplied stop-latch path exists. These files must reflect actual monitoring; a static fabricated ready file provides no protection. Optional telemetry JSONL can contain `at`, `core`, `hbm`, `limits`, `ecc`, `power_w`, `memory_used`. Without telemetry, speed checks still run, but no health summary is produced.

Set `GPU_UUID`, `GUARD_READY`, `GUARD_LATCH` to your own reserved GPU and monitoring paths. An optional API key can be supplied through the `VLLM_API_KEY` environment variable; neither client prints it.

```sh
python3 bench/http_matrix.py \
  --url http://127.0.0.1:8000 --model qwen4 \
  --gpu-uuid "$GPU_UUID" --guard-ready "$GUARD_READY" \
  --latched-stop "$GUARD_LATCH" --out results/local-256k \
  --input-tokens 261888 --output-tokens 256 \
  --concurrency 1 2 3 4 --repeats 2 --mtp-tokens 3 --max-minutes 60

python3 bench/varied_tasks.py \
  --url http://127.0.0.1:8000 --model qwen4 \
  --gpu-uuid "$GPU_UUID" --guard-ready "$GUARD_READY" \
  --latched-stop "$GUARD_LATCH" --out results/local-varied8k \
  --concurrency 1 2 3 4 --repeats 2 --mtp-tokens 3 --max-minutes 30
```

Use a new output directory when changing the server profile, input/output lengths or corpus. Resume skips completed cases; it must not mix different experiments. `--mtp-tokens` records metadata and does not change the server. The client requires an idle server before each case and checks completion counters to detect unrelated traffic.

Before each case, the client waits for at least six idle seconds, core <=55 C and HBM <=65 C, with a 600-second limit. Those waits are recorded and excluded from request timing. This protocol measures cooled batches, not sustained load. A runtime safety stop is not a reason to clear a latch or raise a threshold.

## Meaning of the figures

- The matrix uses repeated-record token-ID prompts. Independent per-request random cache salts prevent unintended prefix sharing. Cold means **zero reused cache tokens with APC still enabled**. Warm reuses each request's own prompt and salt; it does not assume a common prefix across different requests.
- The varied screen appends coding, Russian migration, salt-tank maths and LRU design tasks after background records. The two default batches rotate task order. They are fixed fixture batches, not identical-prompt statistical repetitions. Output is forced to the configured token count, so these throughput fixtures are not a semantic quality score.
- Exact input/output usage, observed `running=C`, a common overlapping decode interval, completion-counter deltas and zero preemptions are required for valid cells. Four queued requests do not pass as four concurrent decodes.
- TTFT is request start to first received content. Decode speed subtracts tokens in the first speculative chunk. Aggregate decode uses all remaining tokens divided by earliest-first to latest-last content; median/request is computed from individual streams. They need not equal concurrency times one another. Aggregate can include decode/prefill overlap stalls.
- E2E includes prefill. The reported p95 E2E is the observed sample quantile, not a production latency SLA. Two batches are a small sample. Client streaming chunks are not GPU per-token timestamps.
- MTP acceptance depends strongly on the prompts. Near-100% acceptance on repeated records must not be extrapolated to arbitrary tasks. Microsecond kernel improvements must not be reported as model tokens/second.

The original production matrix and the portable client share the measurement logic. The public clients were additionally exercised against the real guarded backend with 8,192 input and 64 output tokens: one cold/warm pair and one varied-task case. Those are code-validation pilots, not additional tuning speed claims.
