# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def test_qsa_mtp_index_share_masks_padded_positions_on_skip_topk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MTP skip_topk must mask padded rows (logical_positions < 0) to -1."""
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod

    captured: dict[str, torch.Tensor] = {}

    class _StubIndexer:
        def __init__(self) -> None:
            self.skip_topk = True
            self.block_topk = 4
            self.raw_key_cache = SimpleNamespace(prefix="layer.40.indexer.raw")

        def __call__(self, projected_qk, positions, out, **kwargs):
            return out, (
                torch.zeros((4, 4, 16), dtype=torch.bfloat16),
                torch.ones((4, 4, 16), dtype=torch.bfloat16),
            )

    def _capture_forward(*args, **kwargs):
        captured["positions"] = kwargs["positions"].clone()
        captured["block_indices"] = kwargs["block_indices"].clone()

    # Row 3 is CUDA-graph padding (logical_positions[3] == -1), while
    # topk_positions_buffer[3] retains a stale position from an earlier batch.
    logical_positions = torch.tensor([31, 45, 12, -1], dtype=torch.int64)
    positions_buffer = torch.tensor([31, 45, 12, 16050], dtype=torch.int64)
    block_indices_buffer = torch.tensor(
        [[0, 1, 2, -1], [0, 1, 2, 3], [0, 1, -1, -1], [4000, 4001, 4002, 4003]],
        dtype=torch.int32,
    )
    main_meta = SimpleNamespace(
        num_actual_tokens=4,
        slot_mapping=torch.tensor([0, 1, 2, -1], dtype=torch.int64),
        max_query_len=1,
    )
    idx_meta = SimpleNamespace(
        token_to_req=torch.tensor([0, 1, 2, 0], dtype=torch.int32),
        logical_positions=logical_positions,
    )
    owner = SimpleNamespace(
        layer_name="layer.40.attn",
        kv_cache=torch.zeros((2, 1, 16, 32), dtype=torch.bfloat16),
        index_group=None,
        topk_indices_buffer=block_indices_buffer,
        topk_positions_buffer=positions_buffer,
        _max_decode_query_len=4,
        indexer=_StubIndexer(),
        impl=SimpleNamespace(forward=_capture_forward),
    )

    monkeypatch.setattr(
        qsa_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={
                "layer.40.attn": main_meta,
                "layer.40.indexer.raw": idx_meta,
            }
        ),
    )

    out = torch.empty((4, 4, 16), dtype=torch.bfloat16)
    dummy = torch.zeros((4, 1), dtype=torch.bfloat16)
    qsa_mod.Qwen4ExpQSAAttention._run_qsa(
        owner, dummy, torch.arange(4), None, None, None, out, None, dummy
    )

    assert captured["positions"].tolist() == [31, 45, 12, -1]
    # Active rows keep their compacted step-0 positions intact.
    assert positions_buffer[:3].tolist() == [31, 45, 12]


def test_qsa_mtp_process_weights_materializes_inert_topk_buffers() -> None:
    """Meta-device MTP top-k buffers must materialize to -1, not uninitialized."""
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMultiTokenPredictor

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx_buf = torch.empty((8, 4), dtype=torch.int32, device="meta")
    pos_buf = torch.empty((8,), dtype=torch.int64, device="meta")

    class _StubMTP:
        topk_indices_buffer = idx_buf
        topk_positions_buffer = pos_buf

        def parameters(self):
            yield SimpleNamespace(is_cuda=True, device=target_device)

    stub = _StubMTP()
    Qwen4ExpMultiTokenPredictor.process_weights_after_loading(stub)

    assert not stub.topk_indices_buffer.is_meta
    assert not stub.topk_positions_buffer.is_meta
    assert torch.all(stub.topk_indices_buffer == -1)
    assert torch.all(stub.topk_positions_buffer == -1)
