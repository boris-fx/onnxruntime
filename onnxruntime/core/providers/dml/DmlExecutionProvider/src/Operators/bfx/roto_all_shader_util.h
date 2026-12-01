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

// THE SAME CULL AT POINT GRANULARITY. A run of 256 raster-ordered points is up to 1024 px wide
// (the query's far tier is stride 4), so a run the group cull lets through is mostly points that
// are themselves out of the entry's reach. A point more than satK / sharpness (+ 1) from the
// entry's bbox is farther than that from every segment, and outside the polygon: its union term
// is exactly + 0 and its gradient exactly 0, for the reasons above. So such a point takes no part
// in the entry's scan - "live" below - and the boxes the culled scan works from shrink to the
// entry's reach.
float roto_reach_margin(float sharpness, float satK)
{
    return satK / sharpness + 1.0f;
}

bool roto_point_in_reach(float px, float py, float4 objBox, float m)
{
    return (px >= objBox.x - m) && (px <= objBox.z + m) && (py >= objBox.y - m) && (py <= objBox.w + m);
}

#define ROTO_EMPTY_BOX float4(ROTO_FLT_MAX, ROTO_FLT_MAX, -ROTO_FLT_MAX, -ROTO_FLT_MAX)

bool roto_box_empty(float4 b) { return b.x > b.z || b.y > b.w; }

// a points' bbox cut down to the entry's reach - the bbox of the points that are live, or wider
float4 roto_clip_to_reach(float4 b, float4 objBox, float m)
{
    const float4 c = float4(max(b.x, objBox.x - m), max(b.y, objBox.y - m),
                            min(b.z, objBox.z + m), min(b.w, objBox.w + m));
    if (roto_box_empty(c)) { return ROTO_EMPTY_BOX; }
    return c;
}

#endif // BFX_HLSL_ROTO_ALL_SHADER_UTIL
