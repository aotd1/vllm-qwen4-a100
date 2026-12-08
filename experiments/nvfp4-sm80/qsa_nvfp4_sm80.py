# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental sm80 BF16 QSA over packed E2M1/E4M3 KV.

Derived from the pinned vLLM QSA addressing/online-softmax kernels. Inspired by
lvb-s/vllm-qwen4-sm75's byte codec; this path retains BF16 dot operands and the
current compressed-block/causal-tail selection semantics. No native FP4 math.
"""
import torch
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from .qsa import _select_config as _stock_select_config, _qsa_merge_splitk_kernel
from .qsa_indexer import qsa_selected_tokens, qsa_selection_count, qsa_selection_width

def _select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8=False):
    # Packed byte decoding needs more registers than the BF16 reader. The
    # measured one-warp configs spill hundreds of values; use a narrow tile
    # and four warps, retaining the stock split budget, for this sm80 prototype.
    _, _, _, splits = _stock_select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, False)
    tiles = triton.cdiv(num_columns, 16)
    return 16, 4, tiles, min(splits, tiles)

@triton.jit
def _e4m3_encode(scale):
    bits = scale.to(tl.int32, bitcast=True)
    rounded = bits + 0x7FFFF + ((bits >> 20) & 1)
    normal = (((rounded >> 23) - 120) << 3) | ((rounded >> 20) & 7)
    sub = scale * 512.0
    lower = tl.floor(sub).to(tl.int32)
    delta = sub - lower
    subnormal = lower + ((delta > 0.5) | ((delta == 0.5) & ((lower & 1) != 0))).to(tl.int32)
    return tl.minimum(tl.where(scale < 0.015625, subnormal, normal), 0x7E)

@triton.jit
def _pack_row(dst, x, HEAD_DIM: tl.constexpr):
    groups = tl.reshape(x, (HEAD_DIM // 16, 16))
    abs_x = tl.abs(groups)
    amax = tl.max(tl.where(abs_x == abs_x, abs_x, float('inf')), axis=1)
    scale_codes = _e4m3_encode(tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0))
    scale_codes = tl.where(amax < float('inf'), scale_codes, 0x7F).to(tl.uint8)
    scale = (scale_codes.to(tl.int16) << 7).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    ss = scale[:, None]
    code = ((abs_x > 0.25*ss).to(tl.int32) + (abs_x >= 0.75*ss).to(tl.int32)
          + (abs_x > 1.25*ss).to(tl.int32) + (abs_x >= 1.75*ss).to(tl.int32)
          + (abs_x > 2.5*ss).to(tl.int32) + (abs_x >= 3.5*ss).to(tl.int32)
          + (abs_x > 5.0*ss).to(tl.int32))
    sign = (groups.to(tl.int32, bitcast=True) >> 31) & 1
    lo, hi = tl.split(tl.reshape(code | (sign << 3), (HEAD_DIM // 2, 2)))
    tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
    tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_codes)

@triton.jit
def _decode_fp4(packed, scales, parity):
    nibble = (packed.to(tl.int32) >> (4 * parity)) & 15
    bits = ((nibble & 7) << 9) | ((nibble & 8) << 12)
    mag = bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0
    scale = (scales.to(tl.int16) << 7).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where(scales == 127, float('nan'), mag * scale)

@triton.jit(do_not_specialize=["num_blocks"])
def _store_sm80_kernel(
    cache,
    slots,
    rows,
    stride_block,
    stride_token,
    stride_head,
    stride_row,
    stride_row_head,
    stride_row_dim,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // PAGE_SIZE
    if slot < 0 or page >= num_blocks:
        return

    dims = tl.arange(0, HEAD_DIM)
    x = tl.load(
        rows
        + row.to(tl.int64) * stride_row
        + head * stride_row_head
        + dims * stride_row_dim
    ).to(tl.float32)
    dst = (
        cache
        + page * stride_block
        + (slot % PAGE_SIZE) * stride_token
        + head * stride_head
    )
    _pack_row(dst, x, HEAD_DIM)


def store_cache(
    cache: torch.Tensor, slot_mapping: torch.Tensor, rows: torch.Tensor
) -> None:
    """Write post-RoPE K or V as packed E2M1 plus one E4M3 scale per 16 values."""
    assert current_platform.get_device_capability() == (8, 0)
    assert rows.dtype == torch.bfloat16 and rows.shape[-1] == 256
    assert cache.dtype == torch.uint8 and cache.shape[-1] == 144
    if not slot_mapping.numel():
        return
    _store_sm80_kernel[(slot_mapping.numel(), rows.shape[1])](
        cache,
        slot_mapping,
        rows,
        *cache.stride()[:3],
        *rows.stride(),
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        HEAD_DIM=rows.shape[2],
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _nvfp4_sparse_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            # HiSparse encodes rows using the backing block stride, including padding.
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        key_base = k_cache_ptr + safe_page[None, :] * stride_k_block + page_offset[None, :] * stride_k_token + kv_head * stride_k_head
        key_codes = tl.load(key_base + dim_offsets[:, None] // 2, mask=valid[None, :], other=0)
        key_scales = tl.load(key_base + HEAD_DIM // 2 + dim_offsets[:, None] // 16, mask=valid[None, :], other=0)
        keys = _decode_fp4(key_codes, key_scales, dim_offsets[:, None] % 2).to(tl.bfloat16)
        value_base = v_cache_ptr + safe_page[:, None] * stride_v_block + page_offset[:, None] * stride_v_token + kv_head * stride_v_head
        value_codes = tl.load(value_base + dim_offsets[None, :] // 2, mask=valid[:, None], other=0)
        value_scales = tl.load(value_base + HEAD_DIM // 2 + dim_offsets[None, :] // 16, mask=valid[:, None], other=0)
        values = _decode_fp4(value_codes, value_scales, dim_offsets[None, :] % 2).to(tl.bfloat16)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


def sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    *,
    positions: torch.Tensor | None,
    compress_ratio: int,
    valid_counts: torch.Tensor | None,
) -> torch.Tensor:
    """The split-K kernel (and merge) at _select_config's config."""
    is_fp8 = False
    assert current_platform.get_device_capability() == (8, 0)
    assert q.dtype == out.dtype == torch.bfloat16 and q.shape[-1] == 256
    assert k_cache.dtype == v_cache.dtype == torch.uint8 and k_cache.shape[-1] == 144
    assert valid_counts is None and positions is not None and positions.dtype == torch.int64
    assert indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
    assert q.stride(-1) == out.stride(-1) == k_cache.stride(-1) == v_cache.stride(-1) == 1
    assert indices.stride(-1) == block_table.stride(-1) == token_to_req.stride(0) == positions.stride(0) == 1
    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    physical_indices = valid_counts is not None
    if valid_counts is None:
        assert positions is not None
        positions_or_counts = positions
        block_topk = indices.shape[1]
        selection_width = qsa_selection_width(block_topk, compress_ratio)
    else:
        positions_or_counts = valid_counts
        block_topk = 0
        selection_width = indices.shape[1]
    block_n, partial_warps, num_tiles, num_splits = _select_config(
        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8
    )

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _nvfp4_sparse_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        indices,
        positions_or_counts,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        indices.stride(0),
        positions_or_counts.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)
        if physical_indices
        else 0,
        num_warps=partial_warps,
        num_stages=2,
        launch_pdl=use_pdl,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=use_pdl,
    )
    return out


def warmup(owner, block_table, max_requests, decode_query_len):
    """Compile reachable selector profiles before graph capture; no cache writes."""
    assert current_platform.get_device_capability() == (8, 0)
    cache = owner.kv_cache
    k, v = cache.transpose(1, 2).split(144, dim=-1)
    for n in [1,2,3,4,8,12,16,32,64,128,256,512,1024,2048,4096,8192]:
        q = torch.zeros((n,owner.num_heads,256),dtype=torch.bfloat16,device=cache.device)
        out = torch.empty_like(q);gate=torch.zeros_like(q)
        indices=torch.full((n,owner.block_topk),-1,dtype=torch.int32,device=cache.device)
        positions=torch.full((n,),-1,dtype=torch.int64,device=cache.device)
        requests=torch.full((n,),-1,dtype=torch.int32,device=cache.device)
        for prefill in [False, True]:
            sparse_attention(q,k,v,indices,block_table,requests,prefill,out,gate,
                256**-.5,1.0,positions=positions,compress_ratio=owner.indexer.compress_ratio,valid_counts=None)
    torch.cuda.synchronize()
