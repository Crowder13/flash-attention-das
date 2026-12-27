"""Numerical reference checks for representative official training sizes.

The upstream CUDA suite exercises more training shapes than the regression
tests in this directory.  This file keeps the useful size coverage while
calling the public ``flash_attn_func`` and ``flash_attn_varlen_func`` APIs
directly.  In particular, it covers the upstream head dimensions 59, 111,
160 and 224, sequence boundaries around 1K and 2K, asymmetric Q/K lengths,
and GQA/MQA.  The selected matrix contains 194 FP16/BF16 cases across dense,
cross-attention and varlen training.  Each case compares output, dQ, dK and dV
with a PyTorch FP32 reference and a low-precision PyTorch baseline.

MLA (d=192, d_v=128) is a DAS-only extension that the NV 2.8.3
package rejects at its interface shape check, so it is not part of this
NV-aligned file.

The tests intentionally use dropout=0 and softcap=0.  They are size tests, so
the reference is a small FP32 PyTorch attention implementation followed by a
backward pass.  The tolerance is relative to the corresponding low-precision
PyTorch result, matching the convention used by the existing training tests.

Source size lists
-----------------
``flash-attention/tests/test_flash_attn.py``

The cases are selected to avoid duplicating every existing Cartesian product.
Every upstream training head dimension and every upstream training sequence
pair appears at least once below.  The four dimensions absent from the current
output matrix are exercised at several boundary sizes.
"""

import math

import pytest
import torch


UPSTREAM_HEAD_DIMS = [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256]
MISSING_OUTPUT_HEAD_DIMS = [59, 111, 160, 224]

# Sequence values used by the upstream dense and packed training tests.
UPSTREAM_DENSE_LENGTHS = [97, 128, 200, 384, 768, 1024, 1025, 2048]
UPSTREAM_CROSS_LENGTHS = [
    (113, 203),
    (128, 217),
    (113, 211),
    (108, 256),
    (256, 512),
    (512, 256),
    (1024, 1024),
    (1023, 1024),
    (1024, 1023),
    (2048, 2048),
]
UPSTREAM_VARLEN_LENGTHS = [(1, 147), *UPSTREAM_CROSS_LENGTHS]


def _repeat_kv(x: torch.Tensor, nheads_q: int) -> torch.Tensor:
    if x.shape[2] == nheads_q:
        return x
    assert nheads_q % x.shape[2] == 0
    return x.repeat_interleave(nheads_q // x.shape[2], dim=2)


def _attention_reference(q, k, v, grad_out, causal):
    """FP32 dense reference and gradients for one BSHD attention call."""
    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    qh = q_ref.transpose(1, 2)
    kh = _repeat_kv(k_ref, q_ref.shape[2]).transpose(1, 2)
    vh = _repeat_kv(v_ref, q_ref.shape[2]).transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(q_ref.shape[-1])
    visible = None
    if causal:
        visible = torch.ones(
            q_ref.shape[1], k_ref.shape[1], dtype=torch.bool, device=q.device
        ).tril(diagonal=k_ref.shape[1] - q_ref.shape[1])
        scores = scores.masked_fill(~visible, float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
    if visible is not None and q_ref.shape[1] > k_ref.shape[1]:
        weights = weights.masked_fill(~visible.any(dim=-1).view(1, 1, -1, 1), 0.0)
    out = torch.matmul(weights, vh).transpose(1, 2)
    out = out.to(dtype=q.dtype)
    dq, dk, dv = torch.autograd.grad(out, (q_ref, k_ref, v_ref), grad_out.to(out.dtype))
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


def _attention_low_precision_reference(q, k, v, grad_out, causal):
    """PyTorch low-precision baseline used to scale the FA tolerance."""
    q_ref = q.detach().requires_grad_(True)
    k_ref = k.detach().requires_grad_(True)
    v_ref = v.detach().requires_grad_(True)
    qh = q_ref.transpose(1, 2)
    kh = _repeat_kv(k_ref, q_ref.shape[2]).transpose(1, 2)
    vh = _repeat_kv(v_ref, q_ref.shape[2]).transpose(1, 2)
    scores = torch.matmul(qh / math.sqrt(q_ref.shape[-1]), kh.transpose(-2, -1))
    visible = None
    if causal:
        visible = torch.ones(
            q_ref.shape[1], k_ref.shape[1], dtype=torch.bool, device=q.device
        ).tril(diagonal=k_ref.shape[1] - q_ref.shape[1])
        scores = scores.masked_fill(~visible, float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(vh.dtype)
    if visible is not None and q_ref.shape[1] > k_ref.shape[1]:
        weights = weights.masked_fill(~visible.any(dim=-1).view(1, 1, -1, 1), 0.0)
    out = torch.matmul(weights, vh).transpose(1, 2)
    dq, dk, dv = torch.autograd.grad(out, (q_ref, k_ref, v_ref), grad_out)
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


def _assert_training_result(actual, reference, baseline, tag):
    names = ("output", "dQ", "dK", "dV")
    limits = (0.05, 0.10, 0.10, 0.10)
    multipliers = (2.0, 3.0, 3.0, 3.0)
    for name, got, ref, base, limit, multiplier in zip(
        names, actual, reference, baseline, limits, multipliers
    ):
        assert torch.isfinite(got).all(), f"{tag} {name} contains NaN or Inf"
        assert got.shape == ref.shape
        diff = (got.float() - ref.float()).abs().max().item()
        baseline_diff = (base.float() - ref.float()).abs().max().item()
        threshold = multiplier * baseline_diff + limit
        assert diff <= threshold, (
            f"{tag} {name} max error={diff:.6g} exceeds {threshold:.6g} "
            f"(PyTorch baseline={baseline_diff:.6g})"
        )


def _run_dense_case(batch, sq, sk, hq, hkv, d, causal, dtype, d_v=None):
    from flash_attn import flash_attn_func

    d_v = d if d_v is None else d_v
    torch.manual_seed(17000 + sq + sk + hq + hkv + d + int(causal))
    q = torch.randn(batch, sq, hq, d, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch, sk, hkv, d, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(batch, sk, hkv, d_v, device="cuda", dtype=dtype, requires_grad=True)
    grad_out = torch.empty(batch, sq, hq, d_v, device="cuda", dtype=dtype).normal_()
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=causal, softcap=0.0)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
    ref = _attention_reference(q, k, v, grad_out, causal)
    baseline = _attention_low_precision_reference(q, k, v, grad_out, causal)
    _assert_training_result((out, dq, dk, dv), ref, baseline, f"dense {sq=} {sk=} {d=} {dtype=}")


def _run_varlen_case(sq, sk, hq, hkv, d, causal, dtype, d_v=None):
    from flash_attn import flash_attn_varlen_func

    d_v = d if d_v is None else d_v
    torch.manual_seed(18000 + sq + sk + hq + hkv + d + int(causal))
    q = torch.randn(sq, hq, d, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(sk, hkv, d, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(sk, hkv, d_v, device="cuda", dtype=dtype, requires_grad=True)
    grad_out = torch.empty(sq, hq, d_v, device="cuda", dtype=dtype).normal_()
    cu_q = torch.tensor([0, sq], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, sk], device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        sq,
        sk,
        dropout_p=0.0,
        causal=causal,
        softcap=0.0,
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
    ref = _attention_reference(q[None], k[None], v[None], grad_out[None], causal)
    baseline = _attention_low_precision_reference(
        q[None], k[None], v[None], grad_out[None], causal
    )
    _assert_training_result(
        (out, dq, dk, dv),
        (ref[0][0], ref[1][0], ref[2][0], ref[3][0]),
        (baseline[0][0], baseline[1][0], baseline[2][0], baseline[3][0]),
        f"varlen {sq=} {sk=} {d=} {dtype=}",
    )


# Every upstream head dimension appears at least once.  The four dimensions
# missing from the current output matrix receive extra boundary coverage.
_DENSE_CASES = [
    pytest.param(1, 97, 97, 4, 4, d, False, id=f"dense-s97-d{d}")
    for d in UPSTREAM_HEAD_DIMS
]
_DENSE_CASES += [
    pytest.param(1, 1025, 1025, 4, 4, d, causal, id=f"dense-s1025-d{d}-c{causal}")
    for d in MISSING_OUTPUT_HEAD_DIMS
    for causal in (False, True)
]
_DENSE_CASES += [
    pytest.param(1, 2048, 2048, 4, 4, 128, causal, id=f"dense-s2048-d128-c{causal}")
    for causal in (False, True)
]
_DENSE_CASES += [
    pytest.param(1, seqlen, seqlen, 4, 4, 128, False, id=f"dense-official-s{seqlen}-d128")
    for seqlen in UPSTREAM_DENSE_LENGTHS
    if seqlen not in (97, 2048)
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("batch,sq,sk,hq,hkv,d,causal", _DENSE_CASES)
def test_official_dense_training_sizes(batch, sq, sk, hq, hkv, d, causal, dtype):
    _run_dense_case(batch, sq, sk, hq, hkv, d, causal, dtype)


# All upstream cross-attention sequence pairs appear at d=128.  Extra cases
# use the dimensions that were missing from the current output matrix.
_CROSS_CASES = [
    pytest.param(sq, sk, 4, 4, 128, False, id=f"cross-{sq}x{sk}-d128")
    for sq, sk in UPSTREAM_CROSS_LENGTHS
]
_CROSS_CASES += [
    pytest.param(sq, sk, 8, 2, d, causal, id=f"cross-{sq}x{sk}-d{d}-gqa-c{causal}")
    for sq, sk in ((113, 203), (1023, 1024), (2048, 2048))
    for d in MISSING_OUTPUT_HEAD_DIMS
    for causal in (False, True)
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("sq,sk,hq,hkv,d,causal", _CROSS_CASES)
def test_official_cross_attention_training_sizes(sq, sk, hq, hkv, d, causal, dtype):
    _run_dense_case(1, sq, sk, hq, hkv, d, causal, dtype)


# The upstream varlen suite includes a one-token decode-like case and the
# cross-attention pairs above.  They are run with an actual varlen API call.
_VARLEN_CASES = [
    pytest.param(sq, sk, 4, 4, 128, False, id=f"varlen-{sq}x{sk}-d128")
    for sq, sk in UPSTREAM_VARLEN_LENGTHS
]
_VARLEN_CASES += [
    pytest.param(sq, sk, 8, 1, d, causal, id=f"varlen-{sq}x{sk}-d{d}-mqa-c{causal}")
    for sq, sk in ((1, 147), (1023, 1024), (2048, 2048))
    for d in MISSING_OUTPUT_HEAD_DIMS
    for causal in (False, True)
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("sq,sk,hq,hkv,d,causal", _VARLEN_CASES)
def test_official_varlen_training_sizes(sq, sk, hq, hkv, d, causal, dtype):
    _run_varlen_case(sq, sk, hq, hkv, d, causal, dtype)
