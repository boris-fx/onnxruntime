// bfx::roto_UnionForwardAll - refine's pass 1 for EVERY object of a batch, as ONE shader.
//
// The HLSL port of roto_union_forward_all_kernel in the ml_sdk repo's
// src/Backend/customops/cuda/roto_union_forward.cu (header: roto_union_forward_cu.h), and entry by
// entry exactly roto_union_forward.hlsl: the same scan, the same tail, the same constants.
//
// An ENTRY is one frame of one object:
//   curves   (E, Smax, 2)  entry e's closed polygon in its first ent[e].S points, then padding
//   ent      (E, 2) int32  [range row, sample count S]
//   row_ent  (Q+1+E) int32 the entries BY ROW: Q+1 row starts, then the entry indices - a row's in
//                          object order, which is the order their terms are added in
//   ent_box  (E, 4)        each curve's bbox x0,y0,x1,y1
//   grp_box  (Q, G, 4)     each run of 256 query points' bbox
//
// The grid is over the OUTPUT - one group per run of 256 points of a row, looping over the row's
// entries - so each element of the accumulator is read once and written once however many objects
// there are, and an entry out of a run's reach costs that group one box test.
//
// EVERY BRANCH ON AN ENTRY IS GROUP-UNIFORM (it depends on gid and on tensors, never on gtid), so
// the barriers inside the scan are reached by every thread of the group together.
//
// THE SCAN IS CULLED (roto_culled_scan.h, the port of roto_culled_scan_cu.h): past
// R = 24 / sharpness the term has saturated, so only segments within R of this group's points are
// tested for distance. With segCull 0, or a sharpness that is not a positive number (no R), it
// scans brute - the same result either way.
//
// POINT-LEVEL REACH on top of the group cull (roto_all_shader_util.h): of a run an entry does reach,
// only the points within its reach take part, and the culled scan's boxes are cut down to it. Not
// in the CUDA / Metal kernels (2026-11-30); exact, and would serve there too.
//
// IN PLACE: the host binds log1m_out to log1m_in's own buffer. Then u0 and u8 are the same
// resource; each thread reads and writes its own element only, so the alias is harmless, and a
// run no entry reaches is not written at all.

RWStructuredBuffer<float>  log1mIn      : register(u0); // (Q,P) accumulator - may BE log1mOut
RWStructuredBuffer<float>  curves       : register(u1); // (E,Smax,2)
RWStructuredBuffer<float>  ptsAll       : register(u2); // (Q,P,2)
RWStructuredBuffer<int2>   ent          : register(u3); // (E,2) int32: row, S
RWStructuredBuffer<int>    rowEnt       : register(u4); // (Q+1+E) int32
RWStructuredBuffer<float4> entBox       : register(u5); // (E,4)
RWStructuredBuffer<float>  sharpnessBuf : register(u6); // rank-0
RWStructuredBuffer<float4> grpBox       : register(u7); // (Q,G,4)
RWStructuredBuffer<float>  log1mOut     : register(u8); // (Q,P)

#include "roto_union_forward_all_hlsl.h"
#include "roto_shader_util.h"
#include "roto_all_shader_util.h"
#include "roto_culled_scan.h"

// THE GROUP CULL IS DONE ONCE PER GROUP, NOT ONCE PER THREAD. The test is the same for every
// thread of a group, and written the plain way all 256 of them load every entry's box: measured
// (GTX 1060, 12 objects) that alone was a quarter of the union. So thread t tests the row's entry
// t and leaves the verdict here; the entry loop then reads a groupshared word per entry. Entries
// past the first 256 of a row are tested the plain way.
groupshared uint ufaReach[ROTO_UFA_BLOCK];

[numthreads(ROTO_UFA_BLOCK, 1, 1)]
void roto_union_forward_all(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint3 dtid : SV_DispatchThreadID)
{
    const uint q = gid.y;
    const uint p = dtid.x;
    const bool active = p < (uint)P;
    const uint o = q * (uint)P + p;

    const uint tid = gtid.x;

    const float sharpness = sharpnessBuf[0];
    // the union's saturation radius - past it the term is exactly the saturated value
    const float R = ROTO_SAT_K / sharpness;
    const bool cull = segCull != 0 && sharpness > 0.0f;           // group-uniform
    float4 wb = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pb = float4(0.0f, 0.0f, 0.0f, 0.0f);
    // POINT-LEVEL REACH (roto_all_shader_util.h): same switch, same margin, as the group cull
    const bool reach = cullGroups != 0 && sharpness > 0.0f;
    const float reachM = roto_reach_margin(sharpness, ROTO_SAT_K);

    const uint G = ((uint)P + (ROTO_GROUP_POINTS - 1u)) / ROTO_GROUP_POINTS;
    float4 gb = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (cullGroups != 0) { gb = grpBox[q * G + gid.x]; }

    const int i0 = rowEnt[q];
    const int i1 = rowEnt[q + 1u];

    // loaded when the first entry reaches this run - most runs, for most objects, load nothing
    bool touched = false;
    float px = 0.0f;
    float py = 0.0f;
    float acc = 0.0f;

    // GROUP CULL: out of an entry's reach its term is exactly + 0
    if (cullGroups != 0) {
        uint r = 0u;
        if ((int)tid < i1 - i0) {
            const uint et = (uint)rowEnt[(uint)Q + 1u + (uint)i0 + tid];
            r = roto_box_out_of_reach(entBox[et], gb, sharpness, ROTO_SAT_K) ? 0u : 1u;
        }
        ufaReach[tid] = r;
        GroupMemoryBarrierWithGroupSync();
    }

    for (int i = i0; i < i1; i++) {
        const int k = i - i0;
        if (cullGroups != 0 && k < ROTO_UFA_BLOCK && ufaReach[k] == 0u) { continue; }

        const uint e = (uint)rowEnt[(uint)Q + 1u + (uint)i];
        const float4 ob = entBox[e];
        if (cullGroups != 0 && k >= ROTO_UFA_BLOCK && roto_box_out_of_reach(ob, gb, sharpness, ROTO_SAT_K)) {
            continue;
        }

        if (!touched) {
            touched = true;
            if (active) {
                px = ptsAll[o * 2u];
                py = ptsAll[o * 2u + 1u];
                acc = log1mIn[o];
            }
            // the points' bboxes, once: they are the same for every entry of this run
            if (cull) { roto_cull_boxes(tid, px, py, active, wb, pb); }
        }

        // the points of this run the entry reaches at all, and their boxes: the run's, cut down
        // to the entry's reach. No such point in the whole run - nothing to do (group-uniform).
        bool live = active;
        float4 wbE = wb;
        float4 pbE = pb;
        if (reach) {
            live = active && roto_point_in_reach(px, py, ob, reachM);
            if (cull) {
                pbE = roto_clip_to_reach(pb, ob, reachM);
                if (roto_box_empty(pbE)) { continue; }
                wbE = roto_clip_to_reach(wb, ob, reachM);
            }
        }

        const uint curveF = e * (uint)Smax * 2u;
        const int S = ent[e].y;

        float bestD2;
        int bestIdx;
        int crossings;
        if (cull) {
            roto_culled_scan(curveF, S, px, py, live, R, wbE, pbE, tid, (segCull & 2) != 0, bestD2, bestIdx, crossings);
        } else {
            roto_brute_scan(curveF, S, px, py, live, tid, bestD2, bestIdx, crossings);
        }

        if (live) {
            // exactly the per-object shader's tail, added in entry order
            // past R the term has saturated: dist = R gives exactly the saturated value, and the
            // culled scan only knows the nearest segment within R
            const float dist = (cull && bestD2 >= R * R)
                ? R : sqrt(bestD2 < ROTO_DIST_EPS ? ROTO_DIST_EPS : bestD2);
            const bool inside = (crossings & 1) != 0;
            const float occ = 1.0f / (1.0f + exp(sharpness * (inside ? -dist : dist)));
            // log(1 - x), NOT log1p(-x) - see roto_union_forward.hlsl
            const float occC = occ > ROTO_OCC_MAX ? ROTO_OCC_MAX : occ;
            acc = acc + log(1.0f - occC);
        }
    }

    if (active) {
        if (touched) {
            log1mOut[o] = acc;
        } else if (inPlace == 0) {
            // THE COPY-THROUGH IS LOAD-BEARING out of place - see roto_union_forward.hlsl
            log1mOut[o] = log1mIn[o];
        }
    }
}
