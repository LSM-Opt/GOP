import torch
from rebel import triton
from rebel.triton import language as tl
from rebel.triton.language.extra.rbln import libdevice as rblib
from torch.library import register_fake, triton_op


STREAMLLM_SINK_SIZE = 64


@triton.jit
def streaming_llm_attention_naive_decode(
    query_base,
    key_base,
    value_base,
    kv_cache_base,
    output_base,
    cache_seq_len_base,
    cache_offset_base,
    qk_scale,
    block_table_base,
    dummy,
    NUM_HEAD: tl.constexpr,
    NUM_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUERY_LEN: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    SINK_SIZE: tl.constexpr,
    NUM_BATCH: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    DIM_BLOCK_TABLE: tl.constexpr,
):


    tl.static_assert(QUERY_LEN == 1)
    tl.static_assert(NUM_BATCH >= 1)
    NUM_PARTITION: tl.constexpr = 1
    WINDOW_AXIS: tl.constexpr = 4
    SCORE_AXIS: tl.constexpr = 4
    WIN_SIZE: tl.constexpr = CACHE_LEN - SINK_SIZE

    for batch_id in tl.static_range(0, NUM_BATCH, 1):

        block_table_ptr = tl.make_block_ptr(
            base=block_table_base,
            shape=(NUM_BATCH, NUM_PARTITION),
            strides=(NUM_PARTITION, 1),
            offsets=(batch_id, 0),
            block_shape=(1, 1),
            order=(1, 0),
        )
        tl.static_assert(len(block_table_ptr.type.element_ty.shape) == DIM_BLOCK_TABLE)
        cache_seq_len_ptr = tl.make_block_ptr(
            base=cache_seq_len_base,
            shape=(NUM_BATCH, 1),
            strides=(1, 1),
            offsets=(batch_id, 0),
            block_shape=(1, 1),
            order=(1, 0),
        )
        cache_offset_ptr = tl.make_block_ptr(
            base=cache_offset_base,
            shape=(NUM_BATCH, 1),
            strides=(1, 1),
            offsets=(batch_id, 0),
            block_shape=(1, 1),
            order=(1, 0),
        )
        cache_start = rblib.to_dynamic_index(cache_seq_len_ptr)
        cache_end = rblib.to_dynamic_index(cache_offset_ptr)
        block_number = rblib.to_dynamic_index(block_table_ptr)

        k_block_ptr = tl.make_block_ptr(
            base=key_base,
            shape=(NUM_BATCH, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * 1 * QUERY_LEN * HEAD_DIM,
                1 * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )
        v_block_ptr = tl.make_block_ptr(
            base=value_base,
            shape=(NUM_BATCH, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * 1 * QUERY_LEN * HEAD_DIM,
                1 * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )


        k_win_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(0, block_number, 0, 0, SINK_SIZE, 0),
            block_shape=(1, 1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )
        v_win_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(1, block_number, 0, 0, SINK_SIZE, 0),
            block_shape=(1, 1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )

        k_sink_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(0, block_number, 0, 0, 0, 0),
            block_shape=(1, 1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )
        v_sink_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(1, block_number, 0, 0, 0, 0),
            block_shape=(1, 1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )

        query_ptr = tl.make_block_ptr(
            base=query_base,
            shape=(NUM_BATCH, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * NUM_GROUP * QUERY_LEN * HEAD_DIM,
                NUM_GROUP * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )
        output_ptr = tl.make_block_ptr(
            base=output_base,
            shape=(NUM_BATCH, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * NUM_GROUP * QUERY_LEN * HEAD_DIM,
                NUM_GROUP * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )
        q = tl.load(query_ptr)


        k_state = tl.load(k_block_ptr)
        k_state = tl.reshape(k_state, (1, 1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM))
        k_base = rblib.dynamic_load(k_win_cache_ptr)
        k_insert = rblib.window_insert(k_base, k_state, WINDOW_AXIS, cache_start)
        k_slice = rblib.window_slice(k_insert, cache_end, WINDOW_AXIS, WIN_SIZE)
        rblib.dynamic_store(k_win_cache_ptr, k_slice)

        k_slice_r = tl.reshape(k_slice, (1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM))
        k_win_t = tl.permute(k_slice_r, (0, 1, 2, 4, 3))
        k_win = tl.broadcast_to(k_win_t, (1, NUM_HEAD, NUM_GROUP, HEAD_DIM, WIN_SIZE))
        scores_win = tl.dot(q, k_win) * qk_scale


        sink_k = rblib.dynamic_load(k_sink_cache_ptr)
        sink_k_r = tl.reshape(sink_k, (1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM))
        sink_k_t = tl.permute(sink_k_r, (0, 1, 2, 4, 3))
        sink_k_b = tl.broadcast_to(
            sink_k_t, (1, NUM_HEAD, NUM_GROUP, HEAD_DIM, SINK_SIZE)
        )
        scores_sink = tl.dot(q, sink_k_b) * qk_scale


        m_sink = tl.max(scores_sink, axis=SCORE_AXIS, keep_dims=True)
        m_win = tl.max(scores_win, axis=SCORE_AXIS, keep_dims=True)
        m = tl.maximum(m_sink, m_win)
        exp_sink = tl.exp(scores_sink - m)
        exp_win = tl.exp(scores_win - m)
        denom = tl.sum(exp_sink, axis=SCORE_AXIS, keep_dims=True) + tl.sum(
            exp_win, axis=SCORE_AXIS, keep_dims=True
        )


        v_state = tl.load(v_block_ptr)
        v_state = tl.reshape(v_state, (1, 1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM))
        v_base = rblib.dynamic_load(v_win_cache_ptr)
        v_insert = rblib.window_insert(v_base, v_state, WINDOW_AXIS, cache_start)
        v_slice = rblib.window_slice(v_insert, cache_end, WINDOW_AXIS, WIN_SIZE)
        rblib.dynamic_store(v_win_cache_ptr, v_slice)

        v_slice_r = tl.reshape(v_slice, (1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM))
        v_win = tl.broadcast_to(
            v_slice_r, (1, NUM_HEAD, NUM_GROUP, WIN_SIZE, HEAD_DIM)
        )
        out_win = tl.dot(exp_win, v_win)


        sink_v = rblib.dynamic_load(v_sink_cache_ptr)
        sink_v_r = tl.reshape(sink_v, (1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM))
        sink_v_b = tl.broadcast_to(
            sink_v_r, (1, NUM_HEAD, NUM_GROUP, SINK_SIZE, HEAD_DIM)
        )
        out_sink = tl.dot(exp_sink, sink_v_b)

        attn_out = (out_sink + out_win) / denom
        tl.store(output_ptr, attn_out)


def warmup(func, *args):
    kernel = func.warmup(*args, grid=(1,), host_layout="1:2:3")
    rblib.write_rtosa(kernel, args)

    return kernel


@triton_op("rbln_triton_ops::streaming_llm_attention_naive_decode", mutates_args=())
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seq_len: torch.Tensor,
    cache_offset: torch.Tensor,
    qk_scale: torch.Tensor,
    block_table: torch.Tensor,
    dummy: torch.Tensor,
) -> torch.Tensor:

    original_dtype = query.dtype

    query = query.to(torch.float32)
    key = key.to(torch.float32)
    value = value.to(torch.float32)
    kv_cache = kv_cache.to(torch.float32)
    qk_scale = qk_scale.to(torch.float32)
    output = torch.empty_like(query)

    query = rblib.align_tensor_last_dim_to_64(query)
    key = rblib.align_tensor_last_dim_to_64(key)
    value = rblib.align_tensor_last_dim_to_64(value)

    NUM_HEAD = query.shape[1]
    NUM_GROUP = query.shape[2]
    HEAD_DIM = query.shape[-1]
    QUERY_LEN = query.shape[-2]
    CACHE_LEN = kv_cache.shape[-2]
    SINK_SIZE = STREAMLLM_SINK_SIZE
    NUM_BATCH = query.shape[0]
    NUM_BLOCK = kv_cache.shape[1]
    DIM_BLOCK_TABLE = block_table.dim()

    params = [
        query,
        key,
        value,
        kv_cache,
        output,
        cache_seq_len,
        cache_offset,
        qk_scale,
        block_table,
        qk_scale,
        NUM_HEAD,
        NUM_GROUP,
        HEAD_DIM,
        QUERY_LEN,
        CACHE_LEN,
        SINK_SIZE,
        NUM_BATCH,
        NUM_BLOCK,
        DIM_BLOCK_TABLE,
    ]

    warmup(streaming_llm_attention_naive_decode, *params)

    return output.to(original_dtype)


@register_fake("rbln_triton_ops::streaming_llm_attention_naive_decode")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seq_len: torch.Tensor,
    cache_offset: torch.Tensor,
    qk_scale: torch.Tensor,
    block_table: torch.Tensor,
    dummy: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(query)



# TODO: Add a causal mask within each rolling prefill chunk.
@triton.jit
def streaming_llm_attention_naive_prefill_window(
    query_base,
    key_base,
    value_base,
    kv_cache_base,
    output_base,
    cache_seq_len_base,
    cache_offset_base,
    qk_scale,
    block_table_base,
    win_mask_base,
    NUM_HEAD: tl.constexpr,
    NUM_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUERY_LEN: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    SINK_SIZE: tl.constexpr,
    NUM_BATCH: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    DIM_BLOCK_TABLE: tl.constexpr,
):


    tl.static_assert(QUERY_LEN >= 1)
    tl.static_assert(NUM_BATCH == 1)
    NUM_PARTITION: tl.constexpr = 1
    WINDOW_AXIS: tl.constexpr = 4
    WIN_SIZE: tl.constexpr = CACHE_LEN - SINK_SIZE
    SCORE_LEN: tl.constexpr = CACHE_LEN + QUERY_LEN

    for batch_id in tl.static_range(0, NUM_BATCH, 1):
        block_table_ptr = tl.make_block_ptr(
            base=block_table_base,
            shape=(NUM_PARTITION,),
            strides=(1,),
            offsets=(batch_id,),
            block_shape=(1,),
            order=(0,),
        )
        tl.static_assert(len(block_table_ptr.type.element_ty.shape) == DIM_BLOCK_TABLE)
        cache_seq_len_ptr = tl.make_block_ptr(
            base=cache_seq_len_base,
            shape=(NUM_BATCH, 1),
            strides=(1, 1),
            offsets=(batch_id, 0),
            block_shape=(1, 1),
            order=(1, 0),
        )
        cache_offset_ptr = tl.make_block_ptr(
            base=cache_offset_base,
            shape=(NUM_BATCH, 1),
            strides=(1, 1),
            offsets=(batch_id, 0),
            block_shape=(1, 1),
            order=(1, 0),
        )
        cache_start = rblib.to_dynamic_index(cache_seq_len_ptr)
        cache_end = rblib.to_dynamic_index(cache_offset_ptr)
        block_number = rblib.to_dynamic_index(block_table_ptr)

        k_block_ptr = tl.make_block_ptr(
            base=key_base,
            shape=(NUM_BATCH, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * 1 * QUERY_LEN * HEAD_DIM,
                1 * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )
        v_block_ptr = tl.make_block_ptr(
            base=value_base,
            shape=(NUM_BATCH, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * 1 * QUERY_LEN * HEAD_DIM,
                1 * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )


        k_win_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(0, block_number, 0, 0, SINK_SIZE, 0),
            block_shape=(1, 1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )
        v_win_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(1, block_number, 0, 0, SINK_SIZE, 0),
            block_shape=(1, 1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )

        k_sink_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(0, block_number, 0, 0, 0, 0),
            block_shape=(1, 1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )
        v_sink_cache_ptr = tl.make_block_ptr(
            base=kv_cache_base,
            shape=(2, NUM_BLOCK, NUM_HEAD, 1, CACHE_LEN, HEAD_DIM),
            strides=(
                NUM_BLOCK * NUM_HEAD * CACHE_LEN * HEAD_DIM,
                NUM_HEAD * CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                CACHE_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(1, block_number, 0, 0, 0, 0),
            block_shape=(1, 1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM),
            order=(5, 4, 3, 2, 1, 0),
        )
        query_ptr = tl.make_block_ptr(
            base=query_base,
            shape=(NUM_BATCH, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * NUM_GROUP * QUERY_LEN * HEAD_DIM,
                NUM_GROUP * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )
        output_ptr = tl.make_block_ptr(
            base=output_base,
            shape=(NUM_BATCH, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            strides=(
                NUM_HEAD * NUM_GROUP * QUERY_LEN * HEAD_DIM,
                NUM_GROUP * QUERY_LEN * HEAD_DIM,
                QUERY_LEN * HEAD_DIM,
                HEAD_DIM,
                1,
            ),
            offsets=(batch_id, 0, 0, 0, 0),
            block_shape=(1, NUM_HEAD, NUM_GROUP, QUERY_LEN, HEAD_DIM),
            order=(4, 3, 2, 1, 0),
        )
        q = tl.load(query_ptr)
        SCORE_AXIS: tl.constexpr = 4


        k_state = tl.load(k_block_ptr)
        k_state = tl.reshape(k_state, (1, 1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM))
        k_base = rblib.dynamic_load(k_win_cache_ptr)
        k_insert = rblib.window_insert(k_base, k_state, WINDOW_AXIS, cache_start)
        k_slice = rblib.window_slice(k_insert, cache_end, WINDOW_AXIS, WIN_SIZE)
        rblib.dynamic_store(k_win_cache_ptr, k_slice)

        k_slice_r = tl.reshape(k_slice, (1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM))
        k_win_t = tl.permute(k_slice_r, (0, 1, 2, 4, 3))
        k_win = tl.broadcast_to(k_win_t, (1, NUM_HEAD, NUM_GROUP, HEAD_DIM, WIN_SIZE))
        scores_win = tl.dot(q, k_win) * qk_scale


        sink_k = rblib.dynamic_load(k_sink_cache_ptr)
        sink_k_r = tl.reshape(sink_k, (1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM))
        sink_k_t = tl.permute(sink_k_r, (0, 1, 2, 4, 3))
        sink_k_b = tl.broadcast_to(
            sink_k_t, (1, NUM_HEAD, NUM_GROUP, HEAD_DIM, SINK_SIZE)
        )
        scores_sink = tl.dot(q, sink_k_b) * qk_scale


        m_sink = tl.max(scores_sink, axis=SCORE_AXIS, keep_dims=True)
        m_win = tl.max(scores_win, axis=SCORE_AXIS, keep_dims=True)
        m = tl.maximum(m_sink, m_win)
        exp_sink = tl.exp(scores_sink - m)
        exp_win = tl.exp(scores_win - m)
        denom = tl.sum(exp_sink, axis=SCORE_AXIS, keep_dims=True) + tl.sum(
            exp_win, axis=SCORE_AXIS, keep_dims=True
        )


        v_state = tl.load(v_block_ptr)
        v_state = tl.reshape(v_state, (1, 1, NUM_HEAD, 1, QUERY_LEN, HEAD_DIM))
        v_base = rblib.dynamic_load(v_win_cache_ptr)
        v_insert = rblib.window_insert(v_base, v_state, WINDOW_AXIS, cache_start)
        v_slice = rblib.window_slice(v_insert, cache_end, WINDOW_AXIS, WIN_SIZE)
        rblib.dynamic_store(v_win_cache_ptr, v_slice)

        v_slice_r = tl.reshape(v_slice, (1, NUM_HEAD, 1, WIN_SIZE, HEAD_DIM))
        v_win = tl.broadcast_to(
            v_slice_r, (1, NUM_HEAD, NUM_GROUP, WIN_SIZE, HEAD_DIM)
        )
        out_win = tl.dot(exp_win, v_win)


        sink_v = rblib.dynamic_load(v_sink_cache_ptr)
        sink_v_r = tl.reshape(sink_v, (1, NUM_HEAD, 1, SINK_SIZE, HEAD_DIM))
        sink_v_b = tl.broadcast_to(
            sink_v_r, (1, NUM_HEAD, NUM_GROUP, SINK_SIZE, HEAD_DIM)
        )
        out_sink = tl.dot(exp_sink, sink_v_b)

        attn_out = (out_sink + out_win) / denom
        tl.store(output_ptr, attn_out)


@triton_op(
    "rbln_triton_ops::streaming_llm_attention_naive_prefill_window", mutates_args=()
)
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seq_len: torch.Tensor,
    cache_offset: torch.Tensor,
    qk_scale: torch.Tensor,
    block_table: torch.Tensor,
    dummy: torch.Tensor,
) -> torch.Tensor:
    original_dtype = query.dtype

    query = query.to(torch.float32)
    key = key.to(torch.float32)
    value = value.to(torch.float32)
    kv_cache = kv_cache.to(torch.float32)
    qk_scale = qk_scale.to(torch.float32)
    output = torch.empty_like(query)

    query = rblib.align_tensor_last_dim_to_64(query)
    key = rblib.align_tensor_last_dim_to_64(key)
    value = rblib.align_tensor_last_dim_to_64(value)

    NUM_HEAD = query.shape[1]
    NUM_GROUP = query.shape[2]
    HEAD_DIM = query.shape[-1]
    QUERY_LEN = query.shape[-2]
    CACHE_LEN = kv_cache.shape[-2]
    SINK_SIZE = STREAMLLM_SINK_SIZE
    NUM_BATCH = query.shape[0]
    NUM_BLOCK = kv_cache.shape[1]
    DIM_BLOCK_TABLE = block_table.dim()


    params = [
        query,
        key,
        value,
        kv_cache,
        output,
        cache_seq_len,
        cache_offset,
        qk_scale,
        block_table,
        qk_scale,
        NUM_HEAD,
        NUM_GROUP,
        HEAD_DIM,
        QUERY_LEN,
        CACHE_LEN,
        SINK_SIZE,
        NUM_BATCH,
        NUM_BLOCK,
        DIM_BLOCK_TABLE,
    ]

    warmup(streaming_llm_attention_naive_prefill_window, *params)

    return output.to(original_dtype)


@register_fake("rbln_triton_ops::streaming_llm_attention_naive_prefill_window")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seq_len: torch.Tensor,
    cache_offset: torch.Tensor,
    qk_scale: torch.Tensor,
    block_table: torch.Tensor,
    dummy: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(query)
