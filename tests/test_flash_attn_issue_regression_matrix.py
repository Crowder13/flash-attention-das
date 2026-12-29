# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Issue-driven FlashAttention quality gates for training regressions.

The parameterized cases target four production-risk families.  They cover
FP32-to-BF16 conversion at scales 1, 3, 10, 30 and 100, SDPA backward with
FP16/BF16 non-contiguous layouts and MQA/GQA, tail head dimensions 40, 48, 56,
97-120 and 225-248, and the long non-causal h=40 grid at seqlen_q=8256 with
head dimensions 160, 192 and 224.  The checks compare FP32 references, dQ/dK/dV
directions, finiteness and input immutability.  They are intentionally focused
regressions and do not replace the complete NVIDIA training-size catalog.

The long grid cases run by default because the current package has been
validated on BW50, BW1100, and H20-equivalent inputs.  Older or unvalidated
kernels can terminate the process with a GPU VM fault, so run this file in an
isolated worker when testing such builds.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F


CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a visible accelerator"
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, b = actual.float(), expected.float()
    return float(torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + 1e-8))


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, b = actual.float().reshape(-1), expected.float().reshape(-1)
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return float((a @ b) / (denom + 1e-12))


def _reference_bshd(q, k, v, grad_out, *, causal=False):
    """FP32 reference with explicit GQA expansion and a lower-right causal mask."""
    qf = q.detach().float().requires_grad_()
    kf = k.detach().float().requires_grad_()
    vf = v.detach().float().requires_grad_()
    hq, hkv = qf.shape[2], kf.shape[2]
    assert hq % hkv == 0
    group = hq // hkv
    kh = kf.repeat_interleave(group, dim=2)
    vh = vf.repeat_interleave(group, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kh) / math.sqrt(qf.shape[-1])
    if causal:
        sq, sk = scores.shape[-2:]
        mask = torch.ones((sq, sk), dtype=torch.bool, device=q.device).triu(1 + sk - sq)
        scores = scores.masked_fill(mask, -torch.inf)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.einsum("bhqk,bkhd->bqhd", probs, vh)
    grads = torch.autograd.grad(out, (qf, kf, vf), grad_out.float())
    return out.detach(), grads


def _reference_sdpa(q, k, v, grad_out, *, causal=False):
    """FP32 reference for SDPA's [batch, heads, sequence, dim] layout."""
    qf = q.detach().float().requires_grad_()
    kf = k.detach().float().requires_grad_()
    vf = v.detach().float().requires_grad_()
    hq, hkv = qf.shape[1], kf.shape[1]
    assert hq % hkv == 0
    group = hq // hkv
    kh = kf.repeat_interleave(group, dim=1)
    vh = vf.repeat_interleave(group, dim=1)
    scores = torch.einsum("bhqd,bhkd->bhqk", qf, kh) / math.sqrt(qf.shape[-1])
    if causal:
        sq, sk = scores.shape[-2:]
        mask = torch.ones((sq, sk), dtype=torch.bool, device=q.device).triu(1 + sk - sq)
        scores = scores.masked_fill(mask, -torch.inf)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.einsum("bhqk,bhkd->bhqd", probs, vh)
    grads = torch.autograd.grad(out, (qf, kf, vf), grad_out.float())
    return out.detach(), grads


@CUDA_REQUIRED
@pytest.mark.parametrize("scale", [1.0, 3.0, 10.0, 30.0, 100.0])
def test_bf16_fp32_to_bf16_rounding_scale_matrix(scale: float):
    """Guard the FP32->BF16 conversion path with forward and backward checks.

    The reference is evaluated from the exact BF16 values supplied to the
    kernel.  This catches a kernel-side truncation that is invisible to a
    simple ``isfinite`` assertion and reproduces the historical scale sweep.
    """
    from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func

    bsz, seqlen, hq, hkv, dim = 2, 65, 8, 2, 64
    g = torch.Generator(device="cpu").manual_seed(12000 + int(scale))
    q32 = torch.randn(bsz * seqlen, hq, dim, generator=g) * scale
    k32 = torch.randn(bsz * seqlen, hkv, dim, generator=g) * scale
    v32 = torch.randn(bsz * seqlen, hkv, dim, generator=g)
    cot32 = torch.randn(bsz * seqlen, hq, dim, generator=g) * 1e-3
    q = q32.to(device="cuda", dtype=torch.bfloat16).requires_grad_()
    kv = torch.stack((k32, v32), dim=1).to(device="cuda", dtype=torch.bfloat16).requires_grad_()
    cot = cot32.to(device="cuda", dtype=torch.bfloat16)
    cu = torch.arange(0, (bsz + 1) * seqlen, seqlen, device="cuda", dtype=torch.int32)

    out = flash_attn_varlen_kvpacked_func(
        q, kv, cu, cu, seqlen, seqlen, 0.0, softmax_scale=None, causal=True
    )
    (out * cot).sum().backward()

    q_ref = q.detach().view(bsz, seqlen, hq, dim)
    kv_ref = kv.detach().view(bsz, seqlen, 2, hkv, dim)
    k_ref, v_ref = kv_ref[:, :, 0], kv_ref[:, :, 1]
    grad_out = cot.view(bsz, seqlen, hq, dim)
    expected_out, (expected_dq, expected_dk, expected_dv) = _reference_bshd(
        q_ref, k_ref, v_ref, grad_out, causal=True
    )
    actual_dk = kv.grad.view(bsz, seqlen, 2, hkv, dim)[:, :, 0]
    actual_dv = kv.grad.view(bsz, seqlen, 2, hkv, dim)[:, :, 1]
    assert torch.isfinite(out).all() and torch.isfinite(q.grad).all() and torch.isfinite(kv.grad).all()
    assert _rel_l2(out.view_as(expected_out), expected_out) < 0.05
    assert _rel_l2(q.grad.view_as(expected_dq), expected_dq) < 0.08
    assert _rel_l2(actual_dk, expected_dk) < 0.08
    assert _rel_l2(actual_dv, expected_dv) < 0.08
    assert _cosine(q.grad, expected_dq) > 0.995


@CUDA_REQUIRED
@pytest.mark.parametrize("scale", [1.0, 3.0, 10.0, 30.0])
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
def test_bf16_fp32_to_bf16_rounding_deep_head_dims(scale: float, head_dim: int):
    """Exercise the conversion path at the common training head widths.

    The historical truncation defect was easiest to expose at D=64, but a
    conversion fix is shared by the D=32/128/256 kernels.  This matrix keeps
    the scale range below the saturated-gradient regime while checking the
    same forward, dQ, dK and dV contracts as the original reproduction.
    """
    from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func

    bsz, seqlen, hq, hkv = 2, 65, 8, 2
    g = torch.Generator(device="cpu").manual_seed(12100 + head_dim + int(scale))
    q32 = torch.randn(bsz * seqlen, hq, head_dim, generator=g) * scale
    k32 = torch.randn(bsz * seqlen, hkv, head_dim, generator=g) * scale
    v32 = torch.randn(bsz * seqlen, hkv, head_dim, generator=g)
    cot32 = torch.randn(bsz * seqlen, hq, head_dim, generator=g) * 1e-3
    q = q32.to(device="cuda", dtype=torch.bfloat16).requires_grad_()
    kv = torch.stack((k32, v32), dim=1).to(device="cuda", dtype=torch.bfloat16).requires_grad_()
    cot = cot32.to(device="cuda", dtype=torch.bfloat16)
    cu = torch.arange(0, (bsz + 1) * seqlen, seqlen, device="cuda", dtype=torch.int32)

    out = flash_attn_varlen_kvpacked_func(
        q, kv, cu, cu, seqlen, seqlen, 0.0, softmax_scale=None, causal=True
    )
    (out * cot).sum().backward()

    q_ref = q.detach().view(bsz, seqlen, hq, head_dim)
    kv_ref = kv.detach().view(bsz, seqlen, 2, hkv, head_dim)
    k_ref, v_ref = kv_ref[:, :, 0], kv_ref[:, :, 1]
    grad_out = cot.view(bsz, seqlen, hq, head_dim)
    expected_out, (expected_dq, expected_dk, expected_dv) = _reference_bshd(
        q_ref, k_ref, v_ref, grad_out, causal=True
    )
    actual_dk = kv.grad.view(bsz, seqlen, 2, hkv, head_dim)[:, :, 0]
    actual_dv = kv.grad.view(bsz, seqlen, 2, hkv, head_dim)[:, :, 1]

    assert torch.isfinite(out).all()
    assert torch.isfinite(q.grad).all() and torch.isfinite(kv.grad).all()
    assert _rel_l2(out.view_as(expected_out), expected_out) < 0.05
    assert _rel_l2(q.grad.view_as(expected_dq), expected_dq) < 0.12
    assert _rel_l2(actual_dk, expected_dk) < 0.12
    assert _rel_l2(actual_dv, expected_dv) < 0.08
    assert _cosine(q.grad, expected_dq) > 0.99


def _noncontiguous_view(x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "contiguous":
        return x
    if kind == "transposed":
        return x.transpose(1, 2).contiguous().transpose(1, 2)
    if kind == "offset":
        # Keep a non-zero storage offset while retaining a 16-byte aligned
        # base address.  This models padded projection buffers seen in
        # training without turning the test into an unaligned-pointer test.
        return F.pad(x, (8, 8))[..., 8:-8]
    raise ValueError(kind)


@CUDA_REQUIRED
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("layout", ["transposed", "offset", "mixed"])
@pytest.mark.parametrize(
    "head_dim",
    [32, 40, 48, 56, 64, 72, 80, 96, 128, 160, 192, 224, 256],
)
@pytest.mark.parametrize("q_len,kv_len,causal", [(33, 65, False), (65, 65, True)])
@pytest.mark.parametrize("hkv", [1, 2], ids=["mqa", "gqa"])
def test_sdpa_noncontiguous_dtype_mqa_gqa_matrix(dtype, layout, head_dim, q_len, kv_len, causal, hkv):
    """Check SDPA backward for both dtypes, MQA/GQA and production-like strides."""
    bsz, hq = 1, 8
    g = torch.Generator(device="cuda").manual_seed(13000 + head_dim + q_len)
    q0 = torch.randn(bsz, hq, q_len, head_dim, generator=g, dtype=dtype, device="cuda")
    k0 = torch.randn(bsz, hkv, kv_len, head_dim, generator=g, dtype=dtype, device="cuda")
    v0 = torch.randn(bsz, hkv, kv_len, head_dim, generator=g, dtype=dtype, device="cuda")
    q = _noncontiguous_view(q0, "contiguous" if layout != "mixed" else "transposed").detach().requires_grad_()
    k = _noncontiguous_view(k0, layout if layout != "mixed" else "transposed").detach().requires_grad_()
    v = _noncontiguous_view(v0, "offset" if layout == "mixed" else layout).detach().requires_grad_()
    if layout == "mixed":
        q = q0.detach().requires_grad_()
    q_before, k_before, v_before = q.detach().clone(), k.detach().clone(), v.detach().clone()

    try:
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=causal, enable_gqa=True
        )
    except TypeError as exc:  # Torch versions before enable_gqa are not comparable.
        pytest.skip(f"torch SDPA has no enable_gqa argument: {exc}")
    grad_out = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, (q, k, v), grad_out)
    expected_out, expected_grads = _reference_sdpa(q, k, v, grad_out, causal=causal)
    assert torch.equal(q.detach(), q_before)
    assert torch.equal(k.detach(), k_before)
    assert torch.equal(v.detach(), v_before)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, expected_out) < 0.04
    for actual, expected in zip(actual_grads, expected_grads):
        assert torch.isfinite(actual).all()
        assert _rel_l2(actual, expected) < 0.10
        assert _cosine(actual, expected) > 0.985


# These are the widths implicated by the d48 and d96 reports.  A non-multiple
# of 8 may be rejected, but it must fail explicitly rather than silently return
# a wrong gradient.  Aligned tail widths must numerically match FP32 reference.
NON_ALIGNED_RISK_DIMS = [40, 48, 56, 97, 104, 111, 112, 120, 225, 232, 239, 240, 248]


@CUDA_REQUIRED
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("head_dim", NON_ALIGNED_RISK_DIMS)
def test_flash_attn_backward_non_aligned_risk_dims(dtype, causal, head_dim):
    """Detect silent dQ/dK/dV corruption in tail-width backward kernels."""
    from flash_attn import flash_attn_func

    bsz, seqlen, heads = 1, 33, 2
    g = torch.Generator(device="cuda").manual_seed(14000 + head_dim)
    q0 = torch.randn(bsz, seqlen, heads, head_dim, generator=g, dtype=dtype, device="cuda")
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    q, k, v = (x.detach().requires_grad_() for x in (q0, k0, v0))
    try:
        out = flash_attn_func(q, k, v, causal=causal)
    except (AssertionError, RuntimeError, ValueError) as exc:
        if head_dim % 8 != 0 and any(token in str(exc).lower() for token in ("head", "multiple", "unsupported", "gradient")):
            pytest.skip(f"explicitly unsupported head_dim={head_dim}: {exc}")
        raise
    grad_out = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, (q, k, v), grad_out)
    expected_out, expected_grads = _reference_bshd(q0, k0, v0, grad_out, causal=causal)
    assert torch.isfinite(out).all(), f"non-finite output at d={head_dim}"
    assert _rel_l2(out, expected_out) < 0.08
    for name, actual, expected in zip(("dQ", "dK", "dV"), actual_grads, expected_grads):
        assert torch.isfinite(actual).all(), f"{name} non-finite at d={head_dim}"
        assert _rel_l2(actual, expected) < 0.12, f"{name} wrong at d={head_dim}"
        assert _cosine(actual, expected) > 0.98, f"{name} direction wrong at d={head_dim}"
    assert torch.equal(q.detach(), q0) and torch.equal(k.detach(), k0) and torch.equal(v.detach(), v0)


@CUDA_REQUIRED
@pytest.mark.parametrize("head_dim", [160, 192, 224])
@pytest.mark.parametrize("seqlen_q", [8191, 8192, 8193, 8256])
def test_long_noncausal_h40_grid_mapping(head_dim, seqlen_q):
    """Regression for the h=40, seqlen_q>8192 grid-axis mismatch."""
    from flash_attn import flash_attn_func

    q = torch.randn(1, seqlen_q, 40, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = flash_attn_func(q, k, v, causal=False)
    torch.cuda.synchronize()
    assert out.shape == q.shape and torch.isfinite(out).all()



