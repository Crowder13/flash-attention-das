// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
//
// HIP implementation of paired G8 prefill. Group membership follows FlashInfer
// PrimsTS (Copyright (c) 2026 by FlashInfer team, Apache-2.0). Record layout
// follows AITER QSA (Copyright (C) 2026, Advanced Micro Devices, Inc., MIT).
// See THIRD_PARTY_NOTICES.md for the sources and changes.
#pragma once

#include "sparse_gqa_paged_attention.h"

namespace sparse_gqa_paged_detail::g8_pair {

using namespace sparse_attention_detail::mmac;
using sparse_attention_detail::CacheStrides;

// Bound the scratch independently of the physical page pool. Each request
// has up to 16 pages of 2176 tokens. A quad holds four consecutive tokens.
constexpr int kSlots = 2051;
constexpr int kGroups = (kSlots + 3) / 4;
constexpr int kQuads = 16 * 2176 / 4;
constexpr int kWords = kQuads / 32;
constexpr int kRecordBytes = 2 * 4 * 256;
constexpr int kPlanStride = (1 + 2 * kGroups + 7 + 3) & ~3;  // count, records, tile padding
constexpr int kPolicy = 3;
using Words4 = __attribute__((vector_size(16))) uint32_t;

struct Workspace {
    int32_t *plan;
    uint32_t *used;
    uint32_t *failed;
    uint8_t *packed;
    int32_t *order;
    int quads;
};

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
// One CTA produces an ordered union. Each record contains a logical quad ID
// and two independent 4-bit masks. A bitmap alone cannot retain duplicates
// or multiple partial quads, so decline those inputs before consuming it.
__global__ void make_plan(Workspace ws, const int32_t *indices, int64_t stride,
                          const int32_t *owners, int64_t rows, int64_t requests) {
#if defined(__gfx936__)
    if (*ws.order != kPolicy) return;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int64_t row = 2LL * blockIdx.x;
    const int req = owners[row];
    if (req < 0 || req >= requests || (row + 1 < rows && req != owners[row + 1])) {
        if (!tid) atomicOr(ws.failed, 1u);
        return;
    }
    __shared__ uint32_t bits[2][kWords];
    __shared__ int partial[2], counts[4];
    for (int w = tid; w < kWords; w += 256) bits[0][w] = bits[1][w] = 0;
    if (tid < 2) partial[tid] = -1;
    __syncthreads();

    // Issue the independent index loads before the LDS updates. Never read
    // slot 2051 or the missing partner of an odd last row.
    constexpr int batches = (2 * kGroups + 255) / 256;
    int ids[batches][4];
#pragma unroll
    for (int j = 0; j < batches; ++j) {
        const int pos = tid + 256 * j, y = pos / kGroups, slot = 4 * (pos % kGroups);
#pragma unroll
        for (int t = 0; t < 4; ++t)
            ids[j][t] = y < 2 && row + y < rows && slot + t < kSlots
                ? indices[(row + y) * stride + slot + t] : -1;
    }
#pragma unroll
    for (int j = 0; j < batches; ++j) {
        const int y = (tid + 256 * j) / kGroups;
        const uint32_t first = ids[j][0];
        uint32_t mask = 0;
        bool invalid = first >= uint32_t(4 * ws.quads) || (first & 3);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (ids[j][t] >= 0) {
                mask |= 1u << t;
                invalid |= uint32_t(ids[j][t]) != first + t;
            }
        }
        if (!mask) continue;
        if (invalid) {
            atomicOr(ws.failed, 1u);
            continue;
        }
        const int quad = first / 4;
        const uint32_t bit = 1u << (quad % 32);
        const bool duplicate = atomicOr(&bits[y][quad / 32], bit) & bit;
        const bool extra = mask != 15 && atomicCAS(&partial[y], -1, int(quad | (mask << 16))) != -1;
        if (duplicate || extra) atomicOr(ws.failed, 1u);
    }
    __syncthreads();

    // 272 bitmap words, 256 threads. Each thread owns a contiguous range.
    const int begin = tid * kWords / 256, end = (tid + 1) * kWords / 256;
    int n = 0;
    for (int w = begin; w < end; ++w) {
        const uint32_t live = bits[0][w] | bits[1][w];
        if (live) atomicOr(ws.used + req * kWords + w, live);
        n += __popc(live);
    }
    int prefix = n;
#pragma unroll
    for (int d = 1; d < 64; d *= 2) {
        const int prev = __shfl_up(prefix, d, 64);
        if (lane >= d) prefix += prev;
    }
    if (lane == 63) counts[wave] = prefix;
    __syncthreads();
    int at = prefix - n, total = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (wave > w) at += counts[w];
        total += counts[w];
    }
    int32_t *plan = ws.plan + int64_t(blockIdx.x) * kPlanStride;
    for (int w = begin; w < end; ++w) {
        const uint32_t a = bits[0][w], b = bits[1][w];
        for (uint32_t live = a | b; live; live &= live - 1) {
            const int bit = __ffs(live) - 1, id = 32 * w + bit;
            const int lo = (partial[0] & 0xffff) == id ? partial[0] >> 16 : ((a >> bit) & 1) * 15;
            const int hi = (partial[1] & 0xffff) == id ? partial[1] >> 16 : ((b >> bit) & 1) * 15;
            plan[++at] = id | (lo << 16) | (hi << 20);
        }
    }
    if (tid < 7) plan[1 + total + tid] = 0;
    if (!tid) plan[0] = total;
#endif
}

// A wave writes a quad per KV head. Only referenced records are read, and
// page zero is valid. Reject nonfinite K/V even in masked positions: a
// masked zero probability multiplied by NaN would contaminate the other row.
__global__ void pack_kv(Workspace ws, const uint8_t *k, const uint8_t *v, CacheStrides stride,
                        const int32_t *table, int64_t ts, int64_t pages, int page_size) {
#if defined(__gfx936__)
    if (*ws.order != kPolicy) return;
    const int item = 4 * blockIdx.x + threadIdx.x / 64, lane = threadIdx.x % 64;
    const int req = item / ws.quads, quad = item % ws.quads;
    if (!(ws.used[req * kWords + quad / 32] & (1u << (quad % 32)))) return;
    const int page = table[req * ts + 4 * quad / page_size];
    if (page < 0 || page >= pages) {
        if (!lane) atomicOr(ws.failed, 1u);
        return;
    }
    const int64_t offset = page * stride.block + (4 * quad % page_size) * stride.token +
                           blockIdx.y * stride.head;
    auto *dst = reinterpret_cast<Words4 *>(ws.packed + (item * gridDim.y + blockIdx.y) * kRecordBytes);
    const Words4 key = reinterpret_cast<const Words4 *>(k + offset + (lane / 16) * stride.token)[lane % 16];
    dst[lane] = key;
    const int col = lane % 16, part = lane / 16;
    uint32_t value[4], nonfinite = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        value[i] = reinterpret_cast<const uint32_t *>(v + offset + i * stride.token)[col * 4 + part];
        nonfinite |= ((key[i] & 0x7c7c7c7cu) + 0x04040404u) |
                     ((value[i] & 0x7c7c7c7cu) + 0x04040404u);
    }
    Words4 transposed;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        transposed[i] = paged_pack_v_column(value[0], value[1], value[2], value[3], i);
    dst[64 + lane] = transposed;  // load_tile reads part * 16 + col
    if (__ballot((nonfinite & 0x80808080u) != 0) && !lane) atomicOr(ws.failed, 1u);
#endif
}

// r selects a query row and head for Q and a token for K. g selects a
// 64-channel slice for Q/K and one of the four packed quads for V.
struct Tile {
    Words4 k[4], v[4];
    uint32_t mask;
};

__device__ __forceinline__ Tile load_tile(const uint8_t *base, int heads,
                                         const int32_t *records, int r, int g) {
    const int kr = records[r % 4], vr = records[g];
    const auto *k = reinterpret_cast<const Words4 *>(base + (kr & 0xffff) * heads * kRecordBytes);
    const auto *v = reinterpret_cast<const Words4 *>(base + (vr & 0xffff) * heads * kRecordBytes);
    Tile tile;
    tile.mask = (vr >> (16 + 4 * (r / 8))) & 15;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        tile.k[i] = kr ? k[(r / 4) * 16 + g * 4 + i] : Words4{};
        tile.v[i] = vr ? v[64 + 16 * i + r] : Words4{};
    }
    return tile;
}

// The same flag as the exact-pair reader tells the single-row reader which
// outputs are complete. Don't store anything until all precision checks pass.
__global__ __launch_bounds__(64) void attend(
    Workspace ws, const at::BFloat16 *q, int64_t qs0, int64_t qs1, const int32_t *owners,
    int64_t rows, PagedOutput out, int64_t os0, int64_t os1, const float *ks, const float *vs) {
#if defined(__gfx936__)
    if (*ws.order != kPolicy) return;
    const int lane = threadIdx.x, r = lane % 16, g = lane / 16;
    const int64_t pair = blockIdx.x, row = 2 * pair + r / 8;
    const int h = blockIdx.y, head = 8 * h + r % 8;
    int32_t *done = ws.order + 1 + pair * gridDim.y + h;
    if (!lane) *done = 0;
    if (*ws.failed) return;

    const int32_t *src = ws.plan + pair * kPlanStride;
    const int n = src[0];
    if (!n) return;
    __shared__ __align__(16) int32_t plan[kPlanStride];
    for (int i = lane; i < (n + 11) / 4; i += 64)
        reinterpret_cast<Words4 *>(plan)[i] = reinterpret_cast<const Words4 *>(src)[i];
    __syncthreads();

    Vec8 query[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = load8(q + (row < rows ? row : 2 * pair) * qs0 + head * qs1 + g * 64 + i * 8);
    if (!sparse_try_half_query(query)) return;
    const auto *base = ws.packed + (owners[2 * pair] * ws.quads * gridDim.y + h) * kRecordBytes;
    const float scale = (0.0625f * kLog2E) * *ks;
    Float4 acc[16] = {};
    float maximum = -1.0e20f, sum = 0;
#pragma unroll 1
    for (int i = 0; i < n; i += 8) {
        Tile tile[2];
        Float4 scores[2] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j)
            tile[j] = load_tile(base, gridDim.y, plan + 1 + i + 4 * j, r, g);

        float next = maximum;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const auto &k = tile[j].k[d / 2];
                const auto key = sparse_local_half_key(k[2 * (d % 2)], k[2 * (d % 2) + 1]);
                sparse_half_qk_dot(query[d].x, key.x, scores[j]);
                sparse_half_qk_dot(query[d].y, key.y, scores[j]);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                scores[j][t] = (tile[j].mask >> t) & 1 ? scores[j][t] * scale : -1.0e20f;
                next = fmaxf(next, scores[j][t]);
            }
        }
        next = fmaxf(next, paged_xor16<true>(next));
        next = fmaxf(next, __shfl_xor(next, 32, 64));
        const float alpha = exp2f(maximum - next);
        maximum = next;
        sum *= alpha;
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[d] *= alpha;
        uint32_t bad = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Float4 p;
#pragma unroll
            for (int t = 0; t < 4; ++t)
                p[t] = (tile[j].mask >> t) & 1 ? exp2f(scores[j][t] - next) : 0.f;
            sum += (p[0] + p[1]) + (p[2] + p[3]);

            // Preserve BF16 rounding before the exact power-of-two scale.
            // Only zero or normal, exactly representable half operands enter PV.
            const Half4 rounded = paged_probability<true>(p);
            Words2 words;
            __builtin_memcpy(&words, &rounded, sizeof(words));
            uint16_t bits[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t b = (words[t / 2] >> (16 * (t & 1))) & 0xffffu;
                bad |= b != 0 && (b < 0x3180u || b > 0x3f80u);
                bits[t] = b ? (b - 0x3100u) << 3 : 0;
            }
            Half4 prob;
            __builtin_memcpy(&prob, bits, sizeof(prob));
#pragma unroll
            for (int d = 0; d < 16; ++d)
                sparse_half_qk_dot(prob, paged_e5_half4(tile[j].v[d / 4][d % 4]), acc[d]);
        }
        if (__ballot(bad != 0)) return;
    }
    sum += paged_xor16<true>(sum);
    sum += __shfl_xor(sum, 32, 64);
    if (row < rows) {
        const float inv = sum > 0 ? (*vs * 0x1p-14f) / sum : 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
#pragma unroll
            for (int d = 0; d < 16; d += 4) {
                Float4 values = {acc[d][e], acc[d+1][e], acc[d+2][e], acc[d+3][e]};
                out.store4(row, head, 16 * (g + 4 * e) + d, os0, os1,
                           paged_probability<true>(values * inv));
            }
        }
    }
    if (!lane) *done = 1;
#endif
}
#endif

// Only reached for gfx936 E5, G8, D256, large unsplit prefill with shared
// K/V strides. Use independent base pointers (including separate allocations).
inline bool eligible(const Fp8Launch &a) {
    const auto &k = a.k_cache;
    const auto aligned = reinterpret_cast<uintptr_t>(k.data_ptr()) |
                         reinterpret_cast<uintptr_t>(a.v_cache.data_ptr()) |
                         k.stride(0) | k.stride(1) | k.stride(2);
    return a.logical_indices.size(1) == kSlots && (k.size(1) == 2176 || k.size(1) == 2144) &&
           (aligned & 15) == 0 && k.size(2) <= 2 && a.block_table.size(0) <= 4 &&
           a.q.size(0) <= 16384;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
inline void launch(const Fp8Launch &a, int32_t *order) {
    const auto &k = a.k_cache;
    const int pairs = (a.q.size(0) + 1) / 2, heads = k.size(2), requests = a.block_table.size(0);
    const int quads = std::min<int64_t>(kQuads, a.block_table.size(1) * (k.size(1) / 4));
    auto plan = at::empty({pairs, kPlanStride}, a.logical_indices.options());
    auto flags = at::zeros({1 + requests * kWords}, a.logical_indices.options());
    auto packed = at::empty({requests, quads, heads, kRecordBytes}, k.options().dtype(at::kByte));
    auto *failed = reinterpret_cast<uint32_t *>(flags.data_ptr<int32_t>());
    Workspace ws{plan.data_ptr<int32_t>(), failed + 1, failed, packed.data_ptr<uint8_t>(), order, quads};
    const auto *owners = a.token_to_req.data_ptr<int32_t>();
    make_plan<<<pairs, 256, 0, a.stream>>>(ws, a.logical_indices.data_ptr<int32_t>(),
        a.logical_indices.stride(0), owners, a.q.size(0), requests);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    pack_kv<<<dim3(requests * quads / 4, heads), 256, 0, a.stream>>>(
        ws, static_cast<const uint8_t *>(k.data_ptr()), static_cast<const uint8_t *>(a.v_cache.data_ptr()),
        sparse_attention_detail::cache_strides(k), a.block_table.data_ptr<int32_t>(),
        a.block_table.stride(0), k.size(0), k.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    attend<<<dim3(pairs, heads), 64, 0, a.stream>>>(
        ws, a.q.data_ptr<at::BFloat16>(), a.q.stride(0), a.q.stride(1), owners, a.q.size(0),
        a.output, a.out.stride(0), a.out.stride(1), a.k_scale_ptr, a.v_scale_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
} // namespace sparse_gqa_paged_detail::g8_pair
