#pragma once

// Root constants shared by mha_flash.hlsl (both entry points) and mha_flash.h.

#ifdef __cplusplus
using uint = uint32_t;
struct shader_constants
#else
cbuffer Constants
#endif

{
    uint batch;             // B
    uint seq_q;             // S
    uint seq_kv;            // Skv
    uint num_heads;         // H

    uint q_row_stride;      // elements between two tokens of query and output (H * head_dim)
    uint k_row_stride;      // ... of key
    uint v_row_stride;      // ... of value
    float q_scale;          // softmax scale * log2(e): scores are kept in the log2 domain

    uint has_bias;          // attention_bias present
    uint bias_dim0;         // 1 or B
    uint bias_dim1;         // 1 or H
    uint num_splits;        // split-K count; 1 writes the output directly

    uint keys_per_split;    // multiple of the key tile
    uint num_q_blocks;      // ceil(S / query block)
    uint part_ml_offset;    // float index of the (max, sum) pairs in the partials buffer
    uint combine_groups_x;  // combine pass: thread groups along x

    uint rel_pos_h;         // Kh, 0 unless decomposed rel-pos: bias_buf is rel_h (.., S, Kh), rel_w_buf is
    uint rel_pos_w;         // Kw    rel_w (.., S, Kw), key kh * Kw + kw adds rel_h[kh] + rel_w[kw]
    uint pad0, pad1;
};

#ifdef __cplusplus
const static inline int32_t num_els_constants = sizeof(shader_constants) / 4;
#endif
