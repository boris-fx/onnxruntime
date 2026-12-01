#ifndef BFX_HLSL_ROTO_ALL_SHADER_UTIL
#define BFX_HLSL_ROTO_ALL_SHADER_UTIL

// HLSL-side helpers of the ALL-OBJECTS roto shaders (roto_union_forward_all.hlsl,
// roto_occ_grad_all.hlsl): the GROUP CULL. Included from the .hlsl files only.
//
// The HLSL spelling of rotoBoxOutOfReach in the ml_sdk repo's
// src/Backend/customops/cuda/roto_group_cull_cu.h, which says why a culled run's result is exactly
// the brute one. grp_box (Q, ceil(P/256), 4) is the bounding box x0,y0,x1,y1 of each run of
// ROTO_GROUP_POINTS query points; ent_box (E,4) is each entry's curve bbox, built by the host.
//
// THE CONSTANTS ARE A CONTRACT with roto_group_cull_cu.h / roto_group_cull_cpu.hpp / roto.metal:
//   union     K = 24:     sigmoid(-24) = 3.8e-11, and 1 - 3.8e-11 rounds to 1.0f, so log is 0
//   gradient  K = 88.75:  exp(88.75) overflows float32, so occ = 1 / (1 + inf) is exactly 0
#define ROTO_GROUP_POINTS 256
#define ROTO_SAT_K        24.0f
#define ROTO_SAT_K_GRAD   88.75f

// objBox, groupBox: x0,y0,x1,y1
bool roto_box_out_of_reach(float4 objBox, float4 groupBox, float sharpness, float satK)
{
    // a sharpness that is not a positive number has no saturation radius: nothing is culled
    if (!(sharpness > 0.0f)) { return false; }
    const float m = satK / sharpness + 1.0f;
    return !((objBox.x - m <= groupBox.z) && (objBox.z + m >= groupBox.x) &&
             (objBox.y - m <= groupBox.w) && (objBox.w + m >= groupBox.y));
}

#endif // BFX_HLSL_ROTO_ALL_SHADER_UTIL
