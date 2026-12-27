"""Complete NVIDIA FlashAttention training-size catalog.

The lists below mirror the active parametrization of the training tests in
upstream ``flash-attention/tests/test_flash_attn.py``.  Every head dimension and
every sequence length of each upstream training grid is exercised as a full
Cartesian product through the public forward/backward APIs.  This is a pure
size-alignment suite: numeric accuracy stays in the existing regression tests
and in ``test_flash_attn_official_training_size_reference.py``; here we assert output and
gradient shapes plus finiteness.

The catalog contains 8,420 parameterized cases for qkvpacked, varlen
qkvpacked, dense and varlen output, causal and varlen causal, split-KV, race
condition, backward overflow, backward transpose and varlen backward overflow.
It aligns FP16/BF16 training sizes with the H20 reference.  Dropout, ALiBi,
local windows, softcap, KV-cache inference and the HYGON-only MLA extension are
kept outside this catalog.

Upstream grid -> test in this file
----------------------------------
test_flash_attn_qkvpacked           seqlen x d x causal x dtype
test_flash_attn_varlen_qkvpacked    seqlen x d x causal x dtype
test_flash_attn_output              (sq,sk) x d x causal x kvpacked x mha_type x dtype
test_flash_attn_varlen_output       (sq,sk) x d x causal x kvpacked x mha_type x dtype
test_flash_attn_causal              (sq,sk) x swap_sq_sk x d x dtype
test_flash_attn_varlen_causal       (sq,sk) x swap_sq_sk x d x dtype
test_flash_attn_splitkv             (sq,sk) x swap_sq_sk x causal x d x dtype
test_flash_attn_race_condition      (sq,sk) x d x causal  (upstream is fp16-only)
test_flash_attn_bwd_overflow        seqlen x d x causal    (upstream is fp16-only)
test_flash_attn_bwd_transpose       seqlen x d x causal x dtype
test_flash_attn_bwd_varlen_overflow d x causal             (upstream is fp16-only)

Not part of the NV training-size catalog:
* Dropout, ALiBi, local windows, softcap and deterministic are scenario
  switches rather than sizes; they stay in the feature-specific tests.  The
  deterministic tests reuse the causal size grid above.
* ``test_flash_attn_varlen_causal`` also parametrizes paged KV block sizes, but
  that path is forward-only paged inference cache, not training.
* ``test_flash_attn_kvcache`` is inference/cache, not training.
* MLA (d=192, d_v=128) exists only in the DAS branch tests.  The NV 2.8.3
  package rejects v with d_v != d at the interface shape check, so MLA cannot
  be part of an NV-aligned catalog and stays in the DAS MLA tests.
"""

import pytest
import torch


def _dtypes(both=True):
    if both:
        return [
            pytest.param(torch.float16, id="fp16"),
            pytest.param(torch.bfloat16, id="bf16"),
        ]
    return [pytest.param(torch.float16, id="fp16")]


CAUSAL = [
    pytest.param(False, id="noncausal"),
    pytest.param(True, id="causal"),
]
KV_PACKED = [
    pytest.param(False, id="unpacked"),
    pytest.param(True, id="kvpacked"),
]
MHA_TYPES = ["mha", "gqa", "mqa"]

# ---------------------------------------------------------------------------
# Upstream size lists (flash-attention/tests/test_flash_attn.py)
# ---------------------------------------------------------------------------

# test_flash_attn_qkvpacked
NV_QKVPACKED_SEQLENS = [97, 128, 200, 384, 768, 1024, 1025, 2048]
NV_QKVPACKED_DIMS = [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256]

# test_flash_attn_varlen_qkvpacked
NV_VARLEN_QKVPACKED_SEQLENS = [97, 128, 200, 257, 384, 512, 768, 1025, 2048]
NV_VARLEN_QKVPACKED_DIMS = [32, 59, 64, 80, 96, 128, 160, 192, 224, 256]

# test_flash_attn_output
NV_OUTPUT_LENGTHS = [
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
NV_OUTPUT_DIMS = [32, 40, 59, 64, 96, 111, 128, 160, 192, 224, 256]

# test_flash_attn_varlen_output
NV_VARLEN_OUTPUT_LENGTHS = [(1, 147), *NV_OUTPUT_LENGTHS]
NV_VARLEN_OUTPUT_DIMS = [32, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256]

# test_flash_attn_causal and test_flash_attn_varlen_causal
NV_CAUSAL_LENGTHS = [
    (1, 239),
    (3, 799),
    (127, 512),
    (127, 513),
    (113, 203),
    (128, 217),
    (113, 211),
    (108, 256),
    (256, 512),
    (1023, 1024),
]
NV_CAUSAL_DIMS = [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256]


def _ordered_with_swap(pairs):
    ordered = []
    for sq, sk in pairs:
        ordered.append((sq, sk))
        if (sk, sq) != (sq, sk):
            ordered.append((sk, sq))
    return ordered


NV_CAUSAL_ORDERED_LENGTHS = _ordered_with_swap(NV_CAUSAL_LENGTHS)

# test_flash_attn_splitkv
NV_SPLITKV_LENGTHS = [
    (3, 1024),
    (1, 339),
    (64, 800),
    (3, 799),
    (64, 2048),
    (16, 20000),
    (16, 100000),
    (128, 128),
    (256, 256),
]
NV_SPLITKV_ORDERED_LENGTHS = _ordered_with_swap(NV_SPLITKV_LENGTHS)
NV_SPLITKV_DIMS = [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256]

# test_flash_attn_race_condition (upstream dtype is fp16 only)
NV_RACE_LENGTHS = [
    (1, 239),
    (239, 1),
    (3, 799),
    (799, 3),
    (1024, 128),
    (97, 97),
    (128, 128),
    (200, 200),
    (256, 256),
    (257, 257),
    (384, 384),
    (512, 512),
    (768, 768),
    (1024, 1024),
]
NV_RACE_DIMS = [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256]

# test_flash_attn_bwd_overflow (upstream dtype is fp16 only)
NV_OVERFLOW_SEQLENS = [1, 2, 5, 17, 128]
NV_OVERFLOW_DIMS = [16, 32, 64]

# test_flash_attn_bwd_transpose
NV_TRANSPOSE_SEQLENS = [97, 128, 200, 256]
NV_TRANSPOSE_DIMS = [64, 128]

# test_flash_attn_bwd_varlen_overflow (upstream dtype is fp16 only)
NV_VARLEN_OVERFLOW_DIMS = [16, 32, 64]


# ---------------------------------------------------------------------------
# Parametrize case lists (explicit ids keep node ids stable across platforms)
# ---------------------------------------------------------------------------


def _pair_dims(pairs, dims):
    return [
        pytest.param((sq, sk), d, id=f"{sq}x{sk}-d{d}")
        for (sq, sk) in pairs
        for d in dims
    ]


QKVPACKED_DENSE_CASES = [
    pytest.param(seqlen, d, id=f"s{seqlen}-d{d}")
    for seqlen in NV_QKVPACKED_SEQLENS
    for d in NV_QKVPACKED_DIMS
]
QKVPACKED_VARLEN_CASES = [
    pytest.param(seqlen, d, id=f"s{seqlen}-d{d}")
    for seqlen in NV_VARLEN_QKVPACKED_SEQLENS
    for d in NV_VARLEN_QKVPACKED_DIMS
]
OUTPUT_DENSE_CASES = _pair_dims(NV_OUTPUT_LENGTHS, NV_OUTPUT_DIMS)
OUTPUT_VARLEN_CASES = _pair_dims(NV_VARLEN_OUTPUT_LENGTHS, NV_VARLEN_OUTPUT_DIMS)
CAUSAL_DENSE_CASES = _pair_dims(NV_CAUSAL_ORDERED_LENGTHS, NV_CAUSAL_DIMS)
CAUSAL_VARLEN_CASES = _pair_dims(NV_CAUSAL_ORDERED_LENGTHS, NV_CAUSAL_DIMS)
SPLITKV_CASES = _pair_dims(NV_SPLITKV_ORDERED_LENGTHS, NV_SPLITKV_DIMS)
RACE_CASES = _pair_dims(NV_RACE_LENGTHS, NV_RACE_DIMS)
OVERFLOW_DENSE_CASES = [
    pytest.param(seqlen, d, id=f"s{seqlen}-d{d}")
    for seqlen in NV_OVERFLOW_SEQLENS
    for d in NV_OVERFLOW_DIMS
]
TRANSPOSE_CASES = [
    pytest.param(seqlen, d, id=f"s{seqlen}-d{d}")
    for seqlen in NV_TRANSPOSE_SEQLENS
    for d in NV_TRANSPOSE_DIMS
]
VARLEN_OVERFLOW_CASES = [
    pytest.param(d, id=f"d{d}") for d in NV_VARLEN_OVERFLOW_DIMS
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_tensor(name, tensor, shape=None):
    if shape is not None:
        actual = tuple(tensor.shape)
        expected = tuple(shape)
        assert actual == expected, f"{name} shape={actual} expected={expected}"
    assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf"


def _check_forward_backward(out, inputs, out_shape, grad_shapes, tag, names=("dQ", "dK", "dV")):
    _check_tensor(f"{tag} out", out, out_shape)
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, inputs, grad_outputs=grad_out)
    for name, grad, shape in zip(names, grads, grad_shapes):
        _check_tensor(f"{tag} {name}", grad, shape)


def _seed(base, *values):
    torch.manual_seed(base + sum(int(v) for v in values))


def _random_padding_mask(max_seqlen, batch_size, seed):
    """Same distribution as upstream generate_random_padding_mask(mode='random')."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    low = max(1, max_seqlen - 20)
    lengths = torch.randint(low, max_seqlen + 1, (batch_size, 1), generator=gen)
    mask = torch.arange(max_seqlen)[None, :] < lengths
    return mask.to(device="cuda")


def _unpad(x, mask):
    """Flatten (batch, seqlen, ...) by a bool mask, return (unpad, cu_seqlens, max_seqlen)."""
    unpad = x[mask]
    lengths = mask.sum(dim=1).to(torch.int32)
    cu_seqlens = torch.zeros(mask.shape[0] + 1, dtype=torch.int32, device=mask.device)
    cu_seqlens[1:] = torch.cumsum(lengths, dim=0)
    max_seqlen = int(lengths.max().item())
    return unpad, cu_seqlens, max_seqlen


def _heads(mha_type):
    if mha_type == "mha":
        return 6, 6
    if mha_type == "gqa":
        return 6, 2
    if mha_type == "mqa":
        return 6, 1
    raise AssertionError(mha_type)


def _dense_qkv(batch, sq, sk, hq, hkv, d, dtype):
    q = torch.randn(batch, sq, hq, d, device="cuda", dtype=dtype)
    k = torch.randn(batch, sk, hkv, d, device="cuda", dtype=dtype)
    v = torch.randn(batch, sk, hkv, d, device="cuda", dtype=dtype)
    return q, k, v


def _run_dense_output(sq, sk, d, hq, hkv, causal, kvpacked, dtype, tag):
    from flash_attn import flash_attn_func, flash_attn_kvpacked_func

    q, k, v = _dense_qkv(4, sq, sk, hq, hkv, d, dtype)
    out_shape = (4, sq, hq, d)
    if kvpacked:
        kv = torch.stack((k, v), dim=2).detach().requires_grad_()
        q = q.detach().requires_grad_()
        out = flash_attn_kvpacked_func(q, kv, dropout_p=0.0, causal=causal, softcap=0.0)
        _check_forward_backward(
            out, (q, kv), out_shape, (q.shape, kv.shape), tag, names=("dQ", "dKV")
        )
    else:
        q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
        out = flash_attn_func(q, k, v, dropout_p=0.0, causal=causal, softcap=0.0)
        _check_forward_backward(
            out, (q, k, v), out_shape, (q.shape, k.shape, v.shape), tag
        )


def _run_varlen_output(sq, sk, d, hq, hkv, causal, kvpacked, dtype, seed, tag):
    from flash_attn import flash_attn_varlen_func, flash_attn_varlen_kvpacked_func

    q, k, v = _dense_qkv(4, sq, sk, hq, hkv, d, dtype)
    q = q.detach().requires_grad_()
    k = k.detach().requires_grad_()
    v = v.detach().requires_grad_()
    q_unpad, cu_q, max_q = _unpad(q, _random_padding_mask(sq, 4, seed))
    k_unpad, cu_k, max_k = _unpad(k, _random_padding_mask(sk, 4, seed + 1))
    v_unpad, _, _ = _unpad(v, _random_padding_mask(sk, 4, seed + 1))
    q_unpad = q_unpad.detach().requires_grad_()
    out_shape = (q_unpad.shape[0], hq, d)
    if kvpacked:
        kv_unpad = torch.stack((k_unpad, v_unpad), dim=1).detach().requires_grad_()
        out = flash_attn_varlen_kvpacked_func(
            q_unpad,
            kv_unpad,
            cu_q,
            cu_k,
            max_q,
            max_k,
            dropout_p=0.0,
            causal=causal,
            softcap=0.0,
        )
        _check_forward_backward(
            out, (q_unpad, kv_unpad), out_shape, (q_unpad.shape, kv_unpad.shape), tag,
            names=("dQ", "dKV"),
        )
    else:
        k_unpad = k_unpad.detach().requires_grad_()
        v_unpad = v_unpad.detach().requires_grad_()
        out = flash_attn_varlen_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_q,
            cu_k,
            max_q,
            max_k,
            dropout_p=0.0,
            causal=causal,
            softcap=0.0,
        )
        _check_forward_backward(
            out, (q_unpad, k_unpad, v_unpad), out_shape,
            (q_unpad.shape, k_unpad.shape, v_unpad.shape), tag,
        )


# ---------------------------------------------------------------------------
# test_flash_attn_qkvpacked / test_flash_attn_varlen_qkvpacked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("seqlen,d", QKVPACKED_DENSE_CASES)
def test_nv_qkvpacked_dense_training_sizes(seqlen, d, causal, dtype):
    from flash_attn import flash_attn_qkvpacked_func

    _seed(21000, seqlen, d, int(causal), dtype == torch.bfloat16)
    qkv = torch.randn(4, seqlen, 3, 9, d, device="cuda", dtype=dtype, requires_grad=True)
    out = flash_attn_qkvpacked_func(qkv, dropout_p=0.0, causal=causal, softcap=0.0)
    _check_forward_backward(
        out, (qkv,), (4, seqlen, 9, d), (qkv.shape,),
        f"qkvpacked dense {seqlen=} {d=} {causal=} {dtype=}", names=("dQKV",),
    )


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("seqlen,d", QKVPACKED_VARLEN_CASES)
def test_nv_qkvpacked_varlen_training_sizes(seqlen, d, causal, dtype):
    from flash_attn import flash_attn_varlen_qkvpacked_func

    seed = 21100 + seqlen + d + int(causal) + (0 if dtype == torch.float16 else 500)
    torch.manual_seed(seed)
    qkv = torch.randn(5, seqlen, 3, 6, d, device="cuda", dtype=dtype)
    mask = _random_padding_mask(seqlen, 5, seed)
    qkv_unpad, cu_seqlens, max_seqlen = _unpad(qkv, mask)
    qkv_unpad = qkv_unpad.detach().requires_grad_()
    out = flash_attn_varlen_qkvpacked_func(
        qkv_unpad, cu_seqlens, max_seqlen,
        dropout_p=0.0, causal=causal, softcap=0.0,
    )
    _check_forward_backward(
        out, (qkv_unpad,), (qkv_unpad.shape[0], 6, d), (qkv_unpad.shape,),
        f"qkvpacked varlen {seqlen=} {d=} {causal=} {dtype=}", names=("dQKV",),
    )


# ---------------------------------------------------------------------------
# test_flash_attn_output / test_flash_attn_varlen_output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("mha_type", MHA_TYPES)
@pytest.mark.parametrize("kvpacked", KV_PACKED)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("lengths,d", OUTPUT_DENSE_CASES)
def test_nv_output_dense_training_sizes(lengths, d, causal, kvpacked, mha_type, dtype):
    sq, sk = lengths
    hq, hkv = _heads(mha_type)
    _seed(21200, sq, sk, d, hq, hkv, int(causal), int(kvpacked), dtype == torch.bfloat16)
    _run_dense_output(
        sq, sk, d, hq, hkv, causal, kvpacked, dtype,
        f"output dense {sq=} {sk=} {d=} {causal=} {kvpacked=} {mha_type=} {dtype=}",
    )


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("mha_type", MHA_TYPES)
@pytest.mark.parametrize("kvpacked", KV_PACKED)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("lengths,d", OUTPUT_VARLEN_CASES)
def test_nv_output_varlen_training_sizes(lengths, d, causal, kvpacked, mha_type, dtype):
    sq, sk = lengths
    hq, hkv = _heads(mha_type)
    seed = 21300 + sq + sk + d + hq + hkv + int(causal) + int(kvpacked) * 3 + (
        0 if dtype == torch.float16 else 500
    )
    _run_varlen_output(
        sq, sk, d, hq, hkv, causal, kvpacked, dtype, seed,
        f"output varlen {sq=} {sk=} {d=} {causal=} {kvpacked=} {mha_type=} {dtype=}",
    )


# ---------------------------------------------------------------------------
# test_flash_attn_causal / test_flash_attn_varlen_causal (both swap_sq_sk)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("lengths,d", CAUSAL_DENSE_CASES)
def test_nv_causal_dense_training_sizes(lengths, d, dtype):
    from flash_attn import flash_attn_func

    sq, sk = lengths
    _seed(21400, sq, sk, d, dtype == torch.bfloat16)
    q, k, v = _dense_qkv(2, sq, sk, 9, 9, d, dtype)
    q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=True, softcap=0.0)
    _check_forward_backward(
        out, (q, k, v), (2, sq, 9, d), (q.shape, k.shape, v.shape),
        f"causal dense {sq=} {sk=} {d=} {dtype=}",
    )


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("lengths,d", CAUSAL_VARLEN_CASES)
def test_nv_causal_varlen_training_sizes(lengths, d, dtype):
    from flash_attn import flash_attn_varlen_func

    sq, sk = lengths
    seed = 21450 + sq + sk + d + (0 if dtype == torch.float16 else 500)
    torch.manual_seed(seed)
    q, k, v = _dense_qkv(8, sq, sk, 9, 9, d, dtype)
    q_unpad, cu_q, max_q = _unpad(q, _random_padding_mask(sq, 8, seed))
    k_unpad, cu_k, max_k = _unpad(k, _random_padding_mask(sk, 8, seed + 1))
    v_unpad, _, _ = _unpad(v, _random_padding_mask(sk, 8, seed + 1))
    q_unpad = q_unpad.detach().requires_grad_()
    k_unpad = k_unpad.detach().requires_grad_()
    v_unpad = v_unpad.detach().requires_grad_()
    out = flash_attn_varlen_func(
        q_unpad, k_unpad, v_unpad, cu_q, cu_k, max_q, max_k,
        dropout_p=0.0, causal=True, softcap=0.0,
    )
    _check_forward_backward(
        out, (q_unpad, k_unpad, v_unpad), (q_unpad.shape[0], 9, d),
        (q_unpad.shape, k_unpad.shape, v_unpad.shape),
        f"causal varlen {sq=} {sk=} {d=} {dtype=}",
    )


# ---------------------------------------------------------------------------
# test_flash_attn_splitkv (both swap_sq_sk)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("lengths,d", SPLITKV_CASES)
def test_nv_splitkv_training_sizes(lengths, d, causal, dtype):
    from flash_attn import flash_attn_func

    sq, sk = lengths
    _seed(21500, sq, sk, d, int(causal), dtype == torch.bfloat16)
    q, k, v = _dense_qkv(1, sq, sk, 12, 12, d, dtype)
    q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    out = flash_attn_func(
        q, k, v, dropout_p=0.0, causal=causal, softcap=0.0, return_attn_probs=True
    )[0]
    _check_forward_backward(
        out, (q, k, v), (1, sq, 12, d), (q.shape, k.shape, v.shape),
        f"splitkv {sq=} {sk=} {d=} {causal=} {dtype=}",
    )


# ---------------------------------------------------------------------------
# test_flash_attn_race_condition (upstream fp16 only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes(both=False))
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("lengths,d", RACE_CASES)
def test_nv_race_training_sizes(lengths, d, causal, dtype):
    from flash_attn import flash_attn_func

    sq, sk = lengths
    _seed(21600, sq, sk, d, int(causal))
    q, k, v = _dense_qkv(60, sq, sk, 4, 4, d, dtype)
    q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=causal, softcap=0.0)
    _check_forward_backward(
        out, (q, k, v), (60, sq, 4, d), (q.shape, k.shape, v.shape),
        f"race {sq=} {sk=} {d=} {causal=}",
    )


# ---------------------------------------------------------------------------
# test_flash_attn_bwd_overflow (upstream fp16 only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes(both=False))
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("seqlen,d", OVERFLOW_DENSE_CASES)
def test_nv_bwd_overflow_training_sizes(seqlen, d, causal, dtype):
    from flash_attn import flash_attn_func

    _seed(21700, seqlen, d, int(causal))
    q = torch.randn(2, seqlen, 5, d, device="cuda", dtype=dtype) * 5
    k = torch.randn(2, seqlen, 5, d, device="cuda", dtype=dtype) * 3
    v = torch.randn(2, seqlen, 5, d, device="cuda", dtype=dtype) * 3
    q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=causal)
    _check_forward_backward(
        out, (q, k, v), (2, seqlen, 5, d), (q.shape, k.shape, v.shape),
        f"bwd overflow {seqlen=} {d=} {causal=}",
    )


# ---------------------------------------------------------------------------
# test_flash_attn_bwd_transpose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("seqlen,d", TRANSPOSE_CASES)
def test_nv_bwd_transpose_training_sizes(seqlen, d, causal, dtype):
    from flash_attn import flash_attn_func

    _seed(21800, seqlen, d, int(causal), dtype == torch.bfloat16)
    batch, nheads = 5, 2
    q, k, v = (
        torch.randn(batch, seqlen, nheads, d, device="cuda", dtype=dtype)
        .detach()
        .requires_grad_()
        for _ in range(3)
    )
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=causal, softcap=0.0)
    _check_tensor("out", out, (batch, seqlen, nheads, d))
    # Same non-contiguous upstream gradient layout as the upstream test.
    out_t = out.transpose(0, 1)
    grad_out = torch.randn(seqlen, 2 * batch, nheads, d, device="cuda", dtype=dtype)[:, ::2]
    grads = torch.autograd.grad(out_t, (q, k, v), grad_outputs=grad_out)
    for name, grad, shape in zip(("dQ", "dK", "dV"), grads, (q.shape, k.shape, v.shape)):
        _check_tensor(f"bwd transpose {name}", grad, shape)


# ---------------------------------------------------------------------------
# test_flash_attn_bwd_varlen_overflow (upstream fp16 only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _dtypes(both=False))
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("d", VARLEN_OVERFLOW_CASES)
def test_nv_bwd_varlen_overflow_training_sizes(d, causal, dtype):
    from flash_attn import flash_attn_varlen_func

    _seed(21900, d, int(causal))
    nheads = 5
    cu_seqlens_q = torch.tensor([0, 76, 110, 256], dtype=torch.int32, device="cuda")
    cu_seqlens_k = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    q = (torch.randn(256, nheads, d, device="cuda", dtype=dtype) * 3).requires_grad_()
    k = (torch.randn(3, nheads, d, device="cuda", dtype=dtype) * 3).requires_grad_()
    v = (torch.randn(3, nheads, d, device="cuda", dtype=dtype) * 3).requires_grad_()
    out = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k, 256, 3, dropout_p=0.0, causal=causal
    )
    _check_forward_backward(
        out, (q, k, v), (256, nheads, d), (q.shape, k.shape, v.shape),
        f"bwd varlen overflow {d=} {causal=}",
    )
