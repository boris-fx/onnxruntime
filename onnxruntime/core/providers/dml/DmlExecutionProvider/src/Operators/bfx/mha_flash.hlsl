// Flash attention for the com.microsoft.MultiHeadAttention subset described in mha_flash.h:
// separate q/k/v as (B, S, H*D), optional attention_bias (1|B, 1|H, S, Skv), output (B, S, H*D).
// Also bfx.RelPosMultiHeadAttention: the bias is SAM's decomposed rel-pos, rel_h (1|B, 1|H, S, Kh) and
// rel_w (.., S, Kw), summed per key here so the (S, Skv) bias is never materialized either.
// The (S, Skv) score matrix never exists: each thread keeps one query row, walks the keys in tiles
// staged through groupshared memory, and folds them into its output with an online softmax.
//
// Split-K: with few (batch, head, query block) groups the GPU would sit mostly idle, so the keys
// can be divided between num_splits groups. Each then writes an unnormalized partial (o, max, sum)
// and mha_flash_combine merges them.
//
// Compile with -DHEAD_DIM=<multiple of 4> and -DFP16=0|1. Tensors are raw buffers: fp16 is
// unpacked with f16tof32 so no 16-bit shader ops are needed. Math is fp32 throughout.

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif
#ifndef FP16
#define FP16 0
#endif

#define HD4 (HEAD_DIM / 4)
#define BLOCK_Q 64   // queries per group, one per thread
#define BLOCK_K 32   // keys per groupshared tile
#define LOG2E 1.4426950408889634
#define NEG_BIG -1.0e30

RWByteAddressBuffer q_buf    : register(u0);
RWByteAddressBuffer k_buf    : register(u1);
RWByteAddressBuffer v_buf    : register(u2);
RWByteAddressBuffer bias_buf : register(u3);
RWByteAddressBuffer out_buf  : register(u4);
RWByteAddressBuffer part_buf : register(u5); // fp32 partials, only read/written when num_splits > 1
RWByteAddressBuffer rel_w_buf : register(u6); // decomposed rel-pos only; bias_buf then holds rel_h

#include "mha_flash_shader_constants.h"

// e: element index, a multiple of 4
float4 load4(RWByteAddressBuffer buf, uint e)
{
#if FP16
    const uint2 u = buf.Load2(e * 2);
    return float4(f16tof32(u.x), f16tof32(u.x >> 16), f16tof32(u.y), f16tof32(u.y >> 16));
#else
    return asfloat(buf.Load4(e * 4));
#endif
}

float load1(RWByteAddressBuffer buf, uint e)
{
#if FP16
    const uint u = buf.Load((e * 2) & ~3u);
    return f16tof32((e & 1) ? (u >> 16) : u);
#else
    return asfloat(buf.Load(e * 4));
#endif
}

void store4(RWByteAddressBuffer buf, uint e, float4 v)
{
#if FP16
    buf.Store2(e * 2, uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16)));
#else
    buf.Store4(e * 4, asuint(v));
#endif
}

groupshared float4 k_tile[BLOCK_K][HD4];
groupshared float4 v_tile[BLOCK_K][HD4];

[numthreads(BLOCK_Q, 1, 1)]
void mha_flash(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint split = gid.x / num_q_blocks;
    const uint q_block = gid.x % num_q_blocks;
    const uint h = gid.y;
    const uint b = gid.z;
    const uint qi = q_block * BLOCK_Q + tid.x;
    const bool q_valid = qi < seq_q;
    const uint qi_c = min(qi, seq_q - 1); // out-of-range threads still help load the tiles

    float4 q[HD4];
    const uint q_base = (b * seq_q + qi_c) * q_row_stride + h * HEAD_DIM;
    [unroll] for (uint d = 0; d < HD4; d++) { q[d] = load4(q_buf, q_base + d * 4) * q_scale; }

    float4 o[HD4];
    [unroll] for (uint d2 = 0; d2 < HD4; d2++) { o[d2] = 0; }
    float m = NEG_BIG;
    float l = 0;

    // this thread's bias row (rel_h and rel_w rows for decomposed rel-pos)
    const uint bias_row = ((bias_dim0 == 1 ? 0 : b) * bias_dim1 + (bias_dim1 == 1 ? 0 : h)) * seq_q + qi_c;
    const uint bias_base = has_bias ? bias_row * (rel_pos_w ? rel_pos_h : seq_kv) : 0;
    const uint rel_w_base = bias_row * rel_pos_w;

    const uint k_begin = split * keys_per_split;
    const uint k_end = min(seq_kv, k_begin + keys_per_split);

    for (uint k0 = k_begin; k0 < k_end; k0 += BLOCK_K)
    {
        GroupMemoryBarrierWithGroupSync();
        for (uint idx = tid.x; idx < BLOCK_K * HD4; idx += BLOCK_Q)
        {
            const uint j = idx / HD4;
            const uint d = idx % HD4;
            const uint kj = k0 + j;
            float4 kv = 0;
            float4 vv = 0;
            if (kj < k_end)
            {
                kv = load4(k_buf, (b * seq_kv + kj) * k_row_stride + h * HEAD_DIM + d * 4);
                vv = load4(v_buf, (b * seq_kv + kj) * v_row_stride + h * HEAD_DIM + d * 4);
            }
            k_tile[j][d] = kv;
            v_tile[j][d] = vv;
        }
        GroupMemoryBarrierWithGroupSync();

        const uint nk = min((uint)BLOCK_K, k_end - k0);
        float s[BLOCK_K];
        [unroll] for (uint j = 0; j < BLOCK_K; j++)
        {
            float acc = NEG_BIG;
            if (j < nk)
            {
                acc = 0;
                [unroll] for (uint d = 0; d < HD4; d++) { acc += dot(q[d], k_tile[j][d]); }
            }
            s[j] = acc;
        }

        if (rel_pos_w)
        {
            // (kh, kw) of the tile's first key; uniform across the group
            uint kh = k0 / rel_pos_w;
            uint kw = k0 - kh * rel_pos_w;
            float rel_h = load1(bias_buf, bias_base + kh);
            if (rel_pos_w % BLOCK_K == 0)
            {
                // the tile stays in one kh row and its kw run is 4-aligned
                [unroll] for (uint j4 = 0; j4 < BLOCK_K / 4; j4++)
                {
                    const float4 r = (load4(rel_w_buf, rel_w_base + kw + j4 * 4) + rel_h) * LOG2E;
                    s[j4 * 4 + 0] += r.x;
                    s[j4 * 4 + 1] += r.y;
                    s[j4 * 4 + 2] += r.z;
                    s[j4 * 4 + 3] += r.w;
                }
            }
            else
            {
                [unroll] for (uint j = 0; j < BLOCK_K; j++)
                {
                    s[j] += (rel_h + load1(rel_w_buf, rel_w_base + kw)) * LOG2E;
                    if (++kw == rel_pos_w)
                    {
                        kw = 0;
                        kh++;
                        rel_h = load1(bias_buf, bias_base + min(kh, rel_pos_h - 1));
                    }
                }
            }
        }
        else if (has_bias)
        {
            [unroll] for (uint j = 0; j < BLOCK_K; j++)
            {
                if (j < nk) { s[j] += load1(bias_buf, bias_base + k0 + j) * LOG2E; }
            }
        }

        float tile_max = NEG_BIG;
        [unroll] for (uint j1 = 0; j1 < BLOCK_K; j1++) { tile_max = max(tile_max, s[j1]); }

        const float m_new = max(m, tile_max);
        const float alpha = exp2(m - m_new);
        l *= alpha;
        [unroll] for (uint d3 = 0; d3 < HD4; d3++) { o[d3] *= alpha; }
        [unroll] for (uint j2 = 0; j2 < BLOCK_K; j2++)
        {
            const float p = exp2(s[j2] - m_new);
            l += p;
            [unroll] for (uint d = 0; d < HD4; d++) { o[d] += p * v_tile[j2][d]; }
        }
        m = m_new;
    }

    if (!q_valid) { return; }

    if (num_splits == 1)
    {
        const float inv_l = 1.0 / l;
        const uint o_base = (b * seq_q + qi) * q_row_stride + h * HEAD_DIM;
        [unroll] for (uint d = 0; d < HD4; d++) { store4(out_buf, o_base + d * 4, o[d] * inv_l); }
    }
    else
    {
        const uint row = ((split * batch + b) * num_heads + h) * seq_q + qi;
        [unroll] for (uint d = 0; d < HD4; d++) { part_buf.Store4((row * HEAD_DIM + d * 4) * 4, asuint(o[d])); }
        part_buf.Store2((part_ml_offset + row * 2) * 4, asuint(float2(m, l)));
    }
}

// One thread per (batch, head, query, 4 channels): merge the num_splits partials of mha_flash.
[numthreads(64, 1, 1)]
void mha_flash_combine(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint idx = (gid.y * combine_groups_x + gid.x) * 64 + tid.x;
    const uint rows = batch * num_heads * seq_q;
    if (idx >= rows * HD4) { return; }

    const uint row = idx / HD4;
    const uint d = idx % HD4;
    const uint qi = row % seq_q;
    const uint bh = row / seq_q;
    const uint h = bh % num_heads;
    const uint b = bh / num_heads;

    float m_all = NEG_BIG;
    for (uint s = 0; s < num_splits; s++)
    {
        m_all = max(m_all, asfloat(part_buf.Load((part_ml_offset + (s * rows + row) * 2) * 4)));
    }

    float l_all = 0;
    float4 acc = 0;
    for (uint s2 = 0; s2 < num_splits; s2++)
    {
        const uint r = s2 * rows + row;
        const float2 ml = asfloat(part_buf.Load2((part_ml_offset + r * 2) * 4));
        const float w = exp2(ml.x - m_all);
        l_all += ml.y * w;
        acc += w * asfloat(part_buf.Load4((r * HEAD_DIM + d * 4) * 4));
    }

    store4(out_buf, (b * seq_q + qi) * q_row_stride + h * HEAD_DIM + d * 4, acc / l_all);
}
