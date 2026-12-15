###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens"])
def swiglu_with_mask_fwd_kernel(
    # pointers
    x_ptr,
    probs_ptr,
    row_mask_ptr,
    out_ptr,
    # sizes
    num_tokens,
    # strides
    stride_x_token,
    stride_probs_token,
    stride_out_token,
    # clamp
    clamp_limit,
    # metas
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    STORE_AMAX: tl.constexpr = False,
    amax_ptr=None,
):
    # A persistent grid strides over the rows; each row is walked in BLOCK_N-wide column chunks, so a row of any
    # width never has to sit in registers at once. Rows row_mask leaves out are not written.
    # STORE_AMAX: each program also stores amax_ptr[pid], the abs-max of the values it stored (after the
    # rounding to the output dtype), for quantize_fp8_tensorwise's amax_partials. For finite values; how a
    # NaN folds into the max is Triton's tl.maximum default.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    compute_type = tl.float32
    data_type = x_ptr.dtype.element_ty
    if STORE_AMAX:
        amax = tl.zeros([BLOCK_N], dtype=compute_type)

    for row in range(pid, num_tokens, num_programs):
        row_idx = row.to(tl.int64)
        if tl.load(row_mask_ptr + row_idx) != 0:
            probs = tl.load(probs_ptr + row_idx * stride_probs_token).to(compute_type)
            up_ptr = x_ptr + row_idx * stride_x_token
            down_ptr = up_ptr + HIDDEN_SIZE
            for col_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_N):
                col_off = col_start + tl.arange(0, BLOCK_N)
                mask = col_off < HIDDEN_SIZE

                up = tl.load(up_ptr + col_off, mask=mask).to(compute_type)
                down = tl.load(down_ptr + col_off, mask=mask).to(compute_type)

                if HAS_CLAMP:
                    limit = clamp_limit.to(compute_type)
                    up = tl.minimum(up, limit)
                    down = tl.minimum(tl.maximum(down, -limit), limit)

                up = tl.fdiv(up, (1.0 + tl.exp(-up)))
                out = up * down * probs

                out = out.to(data_type)
                tl.store(out_ptr + row_idx * stride_out_token + col_off, out, mask=mask)
                if STORE_AMAX:
                    amax = tl.maximum(amax, tl.where(mask, tl.abs(out.to(compute_type)), 0.0))

    if STORE_AMAX:
        tl.store(amax_ptr + pid, tl.max(amax, axis=0))


@triton.jit(do_not_specialize=["num_tokens"])
def swiglu_with_mask_bwd_kernel(
    # pointers
    grad_out_ptr,
    x_ptr,
    probs_ptr,
    row_mask_ptr,
    grad_x_ptr,
    grad_probs_ptr,
    # sizes
    num_tokens,
    # strides
    stride_grad_out_token,
    stride_x_token,
    stride_probs_token,
    stride_grad_x_token,
    stride_grad_probs_token,
    # clamp
    clamp_limit,
    # metas
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    STORE_AMAX: tl.constexpr = False,
    amax_ptr=None,
):
    # The layout of swiglu_with_mask_fwd_kernel. A row row_mask leaves out gets a zero probs gradient and no input
    # gradient. STORE_AMAX: as in the forward, over the input gradient it stores.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    compute_type = tl.float32
    grad_x_data_type = grad_x_ptr.dtype.element_ty
    grad_probs_data_type = grad_probs_ptr.dtype.element_ty
    if STORE_AMAX:
        amax = tl.zeros([BLOCK_N], dtype=compute_type)

    for row in range(pid, num_tokens, num_programs):
        row_idx = row.to(tl.int64)
        grad_probs_acc = tl.zeros([BLOCK_N], dtype=compute_type)
        if tl.load(row_mask_ptr + row_idx) != 0:
            probs = tl.load(probs_ptr + row_idx * stride_probs_token).to(compute_type)
            up_ptr = x_ptr + row_idx * stride_x_token
            down_ptr = up_ptr + HIDDEN_SIZE
            grad_up_ptr = grad_x_ptr + row_idx * stride_grad_x_token
            grad_down_ptr = grad_up_ptr + HIDDEN_SIZE
            for col_start in tl.static_range(0, HIDDEN_SIZE, BLOCK_N):
                col_off = col_start + tl.arange(0, BLOCK_N)
                mask = col_off < HIDDEN_SIZE

                up = tl.load(up_ptr + col_off, mask=mask).to(compute_type)
                down = tl.load(down_ptr + col_off, mask=mask).to(compute_type)

                if HAS_CLAMP:
                    limit = clamp_limit.to(compute_type)
                    up_kept = up <= limit
                    down_kept = (down >= -limit) & (down <= limit)
                    up = tl.minimum(up, limit)
                    down = tl.minimum(tl.maximum(down, -limit), limit)

                sigmoid = tl.sigmoid(up)
                silu = sigmoid * up

                grad_out = tl.load(grad_out_ptr + row_idx * stride_grad_out_token + col_off, mask=mask).to(
                    compute_type
                )

                grad_probs_acc += grad_out * silu * down

                grad_out_with_probs = grad_out * probs
                grad_down = grad_out_with_probs * silu
                grad_silu = sigmoid * (1.0 + up * (1.0 - sigmoid))
                grad_up = grad_out_with_probs * (down * grad_silu)

                if HAS_CLAMP:
                    grad_up = tl.where(up_kept, grad_up, 0.0)
                    grad_down = tl.where(down_kept, grad_down, 0.0)

                tl.store(grad_up_ptr + col_off, grad_up.to(grad_x_data_type), mask=mask)
                tl.store(grad_down_ptr + col_off, grad_down.to(grad_x_data_type), mask=mask)
                if STORE_AMAX:
                    # the values just stored: the same conversion, which the compiler shares
                    stored = tl.maximum(
                        tl.abs(grad_up.to(grad_x_data_type).to(compute_type)),
                        tl.abs(grad_down.to(grad_x_data_type).to(compute_type)),
                    )
                    amax = tl.maximum(amax, tl.where(mask, stored, 0.0))

        tl.store(
            grad_probs_ptr + row_idx * stride_grad_probs_token,
            tl.sum(grad_probs_acc, dtype=compute_type).to(grad_probs_data_type),
        )

    if STORE_AMAX:
        tl.store(amax_ptr + pid, tl.max(amax, axis=0))


@triton.jit(do_not_specialize=["num_tokens"])
def swiglu_fwd_kernel(
    # pointers
    x_ptr,
    probs_ptr,
    out_ptr,
    # sizes
    num_tokens,
    # strides
    stride_x_token: tl.constexpr,
    stride_probs_token: tl.constexpr,
    stride_out_token: tl.constexpr,
    # clamp
    clamp_limit,
    # metas
    LOAD_WIDTH: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
):
    pid = tl.program_id(0)

    compute_type = tl.float32
    data_type = x_ptr.dtype.element_ty

    half_stride_x_token = stride_x_token // 2

    row_idx = pid.to(tl.int64)
    row_mask = row_idx < num_tokens
    col_off = tl.arange(0, LOAD_WIDTH)
    col_mask = col_off < half_stride_x_token

    mask = row_mask & col_mask

    up_ptr = x_ptr + row_idx * stride_x_token
    down_ptr = up_ptr + half_stride_x_token

    up = tl.load(up_ptr + col_off, mask=mask).to(compute_type)
    down = tl.load(down_ptr + col_off, mask=mask).to(compute_type)

    if HAS_CLAMP:
        limit = clamp_limit.to(compute_type)
        up = tl.minimum(up, limit)
        down = tl.minimum(tl.maximum(down, -limit), limit)

    up = tl.fdiv(up, (1.0 + tl.exp(-up)))
    out = up * down

    probs = tl.load(probs_ptr + row_idx * stride_probs_token)
    out = out * probs

    tl.store(out_ptr + row_idx * stride_out_token + col_off, out.to(data_type), mask=mask)


@triton.jit(do_not_specialize=["num_tokens"])
def swiglu_bwd_kernel(
    # pointers
    grad_out_ptr,
    x_ptr,
    probs_ptr,
    grad_x_ptr,
    grad_probs_ptr,
    # sizes
    num_tokens,
    # strides
    stride_grad_out_token: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_probs_token: tl.constexpr,
    stride_grad_x_token: tl.constexpr,
    stride_grad_probs_token: tl.constexpr,
    # clamp
    clamp_limit,
    # metas
    LOAD_WIDTH: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
):
    pid = tl.program_id(0)

    compute_type = tl.float32
    grad_x_data_type = grad_x_ptr.dtype.element_ty
    grad_probs_data_type = grad_probs_ptr.dtype.element_ty

    half_stride_x_token = stride_x_token // 2

    row_idx = pid.to(tl.int64)
    row_mask = row_idx < num_tokens
    col_off = tl.arange(0, LOAD_WIDTH)
    col_mask = col_off < half_stride_x_token

    mask = row_mask & col_mask

    up_ptr = x_ptr + row_idx * stride_x_token
    down_ptr = up_ptr + half_stride_x_token

    up = tl.load(up_ptr + col_off, mask=mask).to(compute_type)
    down = tl.load(down_ptr + col_off, mask=mask).to(compute_type)

    if HAS_CLAMP:
        limit = clamp_limit.to(compute_type)
        up_kept = up <= limit
        down_kept = (down >= -limit) & (down <= limit)
        up = tl.minimum(up, limit)
        down = tl.minimum(tl.maximum(down, -limit), limit)

    sigmoid = tl.sigmoid(up)
    silu = sigmoid * up

    grad_out = tl.load(grad_out_ptr + row_idx * stride_grad_out_token + col_off, mask=mask).to(compute_type)

    grad_probs = grad_out * silu * down
    grad_probs_sum = tl.sum(grad_probs, dtype=compute_type)

    tl.store(
        grad_probs_ptr + row_idx * stride_grad_probs_token,
        grad_probs_sum.to(grad_probs_data_type),
        mask=row_mask,
    )

    probs = tl.load(probs_ptr + row_idx * stride_probs_token).to(compute_type)

    grad_out_with_probs = grad_out * probs
    grad_down = grad_out_with_probs * silu
    grad_silu = sigmoid * (1.0 + up * (1.0 - sigmoid))
    grad_up = grad_out_with_probs * (down * grad_silu)

    if HAS_CLAMP:
        grad_up = tl.where(up_kept, grad_up, 0.0)
        grad_down = tl.where(down_kept, grad_down, 0.0)

    tl.store(grad_x_ptr + row_idx * stride_grad_x_token + col_off, grad_up.to(grad_x_data_type), mask=mask)
    tl.store(
        grad_x_ptr + row_idx * stride_grad_x_token + stride_grad_x_token // 2 + col_off,
        grad_down.to(grad_x_data_type),
        mask=mask,
    )
