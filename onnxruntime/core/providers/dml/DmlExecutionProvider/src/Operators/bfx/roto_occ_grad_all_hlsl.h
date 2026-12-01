#ifndef BFX_HLSL_ROTO_OCC_GRAD_ALL
#define BFX_HLSL_ROTO_OCC_GRAD_ALL

// bfx::roto_OccGradAll - roto_OccGrad for every ENTRY (one frame of one object) of a batch in one
// node. Everything roto_occ_grad_hlsl.h says about the aggregation scheme holds here unchanged -
// capped grid width, grid-stride over P, a private partial row per block, no global atomics, a
// reduce pass - with the entry in the frame's place:
//
//   grid      (blocksX, E)
//   partials  (blocksX, E, Smax*2 + 1), which is exactly roto_occ_grad_reduce.hlsl's layout with
//             F = E and S = Smax - so that shader is the reduce of this op too, unmodified.
//
// The block MUST be ROTO_GROUP_POINTS (256): a p-chunk of one group is then one run of grp_box,
// which is what makes the group cull a per-chunk, group-uniform test.
#define ROTO_OGA_BLOCK 256

// The grid width's ceiling - see ROTO_OG_MAX_BLOCKS_X. The width itself is chosen per call for a
// target number of thread groups (roto_common.h gradBlocksX), and lowered further when the
// partials temporary (blocksX * E * (Smax*2 + 1) floats) would pass ROTO_OGA_MAX_PARTIAL_FLOATS.
#define ROTO_OGA_MAX_BLOCKS_X 64
#define ROTO_OGA_MAX_PARTIAL_FLOATS (16u * 1024u * 1024u)

// Groupshared slab capacity, in floats - see ROTO_OG_MAX_SLAB_FLOATS. Sized for Smax.
#define ROTO_OGA_MAX_SLAB_FLOATS 2048

// Wave-level aggregation before anything is written - see ROTO_OG_WAVE. Device requirement:
// D3D12_FEATURE_DATA_D3D12_OPTIONS1::WaveOps. Compile with -DROTO_OGA_WAVE=0 to drop it.
#ifndef ROTO_OGA_WAVE
#define ROTO_OGA_WAVE 1
#endif

// Whether the shader contains the culled nearest-segment scan at all - see roto_occ_grad_all.hlsl.
// Both variants are built; the brute one is g_roto_occ_grad_all_brute.
#ifndef ROTO_OGA_SEG_CULL
#define ROTO_OGA_SEG_CULL 1
#endif

#ifdef __cplusplus
namespace roto_occ_grad_all_hlsl {
struct constants
#else
cbuffer Constants
#endif

{
    int E;           // entries; curves is (E,Smax,2), own is (E,P), present/ent/ent_box are (E,..)
    int Smax;        // curve row length; entry e uses its first ent[e].S points
    int P;           // query points per row
    int ext;         // 1 = fit the union against the external matte, 0 = fit own masks. NEVER both.
    int blocksX;     // grid width actually dispatched; the p-stride is blocksX * ROTO_OGA_BLOCK
    int useSlab;     // 1 = aggregate in groupshared, 0 = CAS into this block's own partial row
    int cullGroups;  // 1 = ext mode tests ent_box against grp_box (0 with BFX_ROTO_NO_GROUP_CULL=1)
    int segCull;     // 1 = the culled scan (roto_culled_scan.h; the culled variant only), 0 = brute; + 2 = with the nearest-distance bound
};

#ifdef __cplusplus

#include "GeneratedShaders/roto_occ_grad_all.h"
#include "GeneratedShaders/roto_occ_grad_all_brute.h"
const static inline ComputeShaderConfig cfg{
    g_roto_occ_grad_all, sizeof(g_roto_occ_grad_all), // bytecode
    16, // n bindings: 15 inputs + the partials temporary
    8   // n constants
};
// the same shader without the culled scan
const static inline ComputeShaderConfig cfgBrute{
    g_roto_occ_grad_all_brute, sizeof(g_roto_occ_grad_all_brute),
    16,
    8
};

} // roto_occ_grad_all_hlsl
#endif

#endif
