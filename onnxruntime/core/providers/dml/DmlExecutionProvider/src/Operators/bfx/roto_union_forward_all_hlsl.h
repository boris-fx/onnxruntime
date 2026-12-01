#ifndef BFX_HLSL_ROTO_UNION_FORWARD_ALL
#define BFX_HLSL_ROTO_UNION_FORWARD_ALL

// Thread group width, and the number of polygon points staged per pass - see
// roto_union_forward_hlsl.h. The block MUST be ROTO_GROUP_POINTS (256): one thread group is one
// run of query points of grp_box, which is what makes the group cull a per-group test.
#define ROTO_UFA_BLOCK 256

#ifdef __cplusplus
namespace roto_union_forward_all_hlsl {
struct constants
#else
cbuffer Constants
#endif

{
    int Q;           // range rows; row_ent is (Q + 1 + E)
    int Smax;        // curves is (E,Smax,2); entry e uses its first ent[e].S points
    int P;           // query points per row
    int inPlace;     // 1 = log1m_out IS log1m_in's buffer: what no entry reaches is not written
    int cullGroups;  // 1 = test ent_box against grp_box (0 with BFX_ROTO_NO_GROUP_CULL=1)
    int segCull;     // 1 = the culled scan (roto_culled_scan.h), 0 = the brute one; + 2 = with the nearest-distance bound
};

#ifdef __cplusplus

#include "GeneratedShaders/roto_union_forward_all.h"
const static inline ComputeShaderConfig cfg{
    g_roto_union_forward_all, sizeof(g_roto_union_forward_all), // bytecode
    9, // n bindings: log1m_in, curves, pts_all, ent, row_ent, ent_box, sharpness, grp_box | log1m_out
    6  // n constants
};

} // roto_union_forward_all_hlsl
#endif

#endif
