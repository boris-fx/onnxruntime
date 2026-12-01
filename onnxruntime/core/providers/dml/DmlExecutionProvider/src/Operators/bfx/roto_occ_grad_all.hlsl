// bfx::roto_OccGradAll - refine's pass 2 for EVERY object of a batch, as one scatter shader plus
// the reduce (roto_occ_grad_reduce.hlsl, shared with roto_OccGrad).
//
// Per ENTRY (one frame of one object) this is roto_occ_grad.hlsl - the same scan, the same closed
// form, the same three-level funnel (wave -> groupshared slab -> private partial row), and that
// file and roto_occ_grad_hlsl.h carry the reasoning. The port of roto_occ_grad_all_cu in the ml_sdk
// repo's src/Backend/customops/cuda/roto_occ_grad.cu (header: roto_occ_grad_cu.h). What differs:
//
//   * the block row is an ENTRY: its range row and sample count come from ent (E,2), its curve is
//     a row of curves (E,Smax,2) of which only the first S points are read, own is (E,P) and
//     present (E) by entry. d_curves' padding past S comes out zero (the whole row is zeroed and
//     flushed).
//   * GROUP CULL, ext mode only: a run of 256 query points whose grp_box is out of reach of the
//     entry's ent_box adds exactly nothing to d_curves, so the p-chunk is skipped - no loads, no
//     scan. Own mode has no such skip: own_loss counts every point.
//
//   * THE SCAN IS CULLED (roto_culled_scan.h, the port of roto_culled_scan_cu.h). R is the
//     GRADIENT's radius, 88.75 / sharpness: past it occ is exactly 0 or exactly 1 in float32, so
//     the gradient is exactly 0 and only the parity matters.
//   * POINT-LEVEL CULLS, ext mode only, on top of the group cull (see the shader body): a point out
//     of the entry's reach, or with dL/dU exactly 0, takes no part in the scan or the scatter.
//     Neither is in the CUDA / Metal kernels (2026-11-30); both are exact and would serve there.
//
// TWO VARIANTS ARE COMPILED FROM THIS FILE (GenerateShaders.bat): with the culled scan
// (ROTO_OGA_SEG_CULL=1, the default) and without (=0, "_brute"). Not a runtime switch alone,
// because the culled scan's mere PRESENCE costs the brute path ~20% on a GTX 1060 (measured: same
// groupshared size, so it is the bigger shader, not occupancy by shared memory) - and short curves
// in ext mode, where the group cull has already thrown most chunks away, are faster brute. The
// C++ picks per call; see roto_occ_grad_all.h.

RWStructuredBuffer<float>  curves         : register(u0);  // (E,Smax,2)
RWStructuredBuffer<float>  ptsAll         : register(u1);  // (Q,P,2)
RWStructuredBuffer<uint>   own            : register(u2);  // (E,P)   uint8, packed 4/word
RWStructuredBuffer<uint>   present        : register(u3);  // (E)     uint8, packed 4/word
RWStructuredBuffer<uint>   tgtAll         : register(u4);  // (Q,P)   uint8, packed 4/word
RWStructuredBuffer<uint>   wgtAll         : register(u5);  // (Q,P)   float16, packed 2/word
RWStructuredBuffer<float>  log1mAll       : register(u6);  // (Q,P)
RWStructuredBuffer<float>  dlduAll        : register(u7);  // (Q,P)
RWStructuredBuffer<int2>   ent            : register(u8);  // (E,2) int32: row, S
RWStructuredBuffer<float4> entBox         : register(u9);  // (E,4)
RWStructuredBuffer<float>  sharpnessBuf   : register(u10); // rank-0
RWStructuredBuffer<float>  neighborWtBuf  : register(u11); // rank-0
RWStructuredBuffer<float>  ownWtBuf       : register(u12); // rank-0
RWStructuredBuffer<float>  ownTotalBuf    : register(u13); // rank-0
RWStructuredBuffer<float4> grpBox         : register(u14); // (Q,G,4)
RWByteAddressBuffer        partials       : register(u15); // (blocksX, E, Smax*2 + 1)

#include "roto_occ_grad_all_hlsl.h"
#include "roto_shader_util.h"
#include "roto_all_shader_util.h"
#include "roto_culled_scan.h"

// The gradient slab, as float BIT PATTERNS - HLSL's InterlockedCompareExchange is integer-typed,
// so the accumulator has to be uint and the add happens through asfloat/asuint.
groupshared uint  slab[ROTO_OGA_MAX_SLAB_FLOATS];

// the own term's per-block partial is tree-reduced at the end in rcTileX (roto_culled_scan.h),
// which no scan is using by then
#define red rcTileX

// Float atomic add into the groupshared slab, by compare-and-swap. Cheap as these go: groupshared
// latency, and contention limited to one group of 256 threads (already thinned by the wave
// aggregation) over S*2 slots.
void roto_oga_slab_add(uint idx, float value)
{
    uint expected = slab[idx];
    [loop]
    while (true) {
        const uint desired = asuint(asfloat(expected) + value);
        uint prev;
        InterlockedCompareExchange(slab[idx], expected, desired, prev);
        if (prev == expected) { break; }
        expected = prev;
    }
}

// The same, into this block's PRIVATE row of the partials temporary. Only reached when S is too
// large for the slab; still contended within one group only, never across the grid. Written
// against the global rather than taking the buffer as a parameter - see roto_shader_util.h.
void roto_oga_partial_add(uint idx, float value)
{
    const uint at = idx * 4u;
    uint expected = partials.Load(at);
    [allow_uav_condition] [loop]
    while (true) {
        const uint desired = asuint(asfloat(expected) + value);
        uint prev;
        partials.InterlockedCompareExchange(at, expected, desired, prev);
        if (prev == expected) { break; }
        expected = prev;
    }
}

[numthreads(ROTO_OGA_BLOCK, 1, 1)]
void roto_occ_grad_all(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint3 dtid : SV_DispatchThreadID)
{
    const uint f = gid.y;                      // one ENTRY per block row
    const int2 entF = ent[f];                  // range row, sample count
    const int S = entF.y;                      // this entry's samples, <= Smax
    const uint slots = (uint)Smax * 2u;        // dCurves slots of the entry's ROW, padding included
    const uint rowStride = slots + 1u;         // + the block's own-loss partial
    const uint rowBase = (gid.x * (uint)E + f) * rowStride;   // this block's private row

    const uint qRow = (uint)entF.x;            // row of the (Q,P) stacks this entry reads
    const float sharpness = sharpnessBuf[0];
    const uint curveF = f * (uint)Smax * 2u;

    // GROUP CULL, ext mode only (own_loss counts every point) - see roto_all_shader_util.h
    const bool cullOn = (ext != 0) && (cullGroups != 0);
    const uint G = ((uint)P + (ROTO_GROUP_POINTS - 1u)) / ROTO_GROUP_POINTS;
    float4 objBox = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (cullOn) { objBox = entBox[f]; }
    // POINT-LEVEL CULLS, ext mode only, under the group cull's switch:
    //   * reach (roto_all_shader_util.h) - a point out of the entry's reach has gradient exactly 0;
    //   * dL/dU == 0 - the point's gradient is dldu * (a finite factor), so exactly 0 too. That is
    //     every point the fit weight masks out, and every point where the union is exactly 0 and
    //     so is the target: all the empty background more than 24 / sharpness from any shape.
    const bool reach = cullOn && sharpness > 0.0f;
    const float reachM = roto_reach_margin(sharpness, ROTO_SAT_K_GRAD);

    // SEGMENT CULL - group-uniform. A sharpness that is not a positive number has no R.
    const float R = ROTO_SAT_K_GRAD / sharpness;
#if ROTO_OGA_SEG_CULL
    const bool cull = segCull != 0 && sharpness > 0.0f;
#else
    const bool cull = false;      // the brute variant: everything under `cull` compiles away
#endif

    const uint pStride = (uint)blocksX * ROTO_OGA_BLOCK;

    // ---- zero this block's accumulator ------------------------------------------------------
    // Either the slab or, when S is too large for it, the block's own partial row directly. The
    // row is private to this block, so even the no-slab path never contends across the grid.
    if (useSlab != 0) {
        for (uint i = gtid.x; i < slots; i += ROTO_OGA_BLOCK) { slab[i] = 0u; }
    } else {
        for (uint i = gtid.x; i < slots; i += ROTO_OGA_BLOCK) {
            partials.Store((rowBase + i) * 4u, 0u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float lossAcc = 0.0f;

    // ---- grid-stride over the query points ---------------------------------------------------
    // pBase depends only on gid.x, S, P and blocksX, never on gtid, so the trip count is uniform
    // across the group and the barriers inside are reached by every thread.
    for (uint pBase = gid.x * ROTO_OGA_BLOCK; pBase < (uint)P; pBase += pStride) {

        // This chunk IS one run of grp_box (pBase is a multiple of 256). Out of the entry's reach
        // every point's gradient is exactly 0: skip it whole. GROUP-UNIFORM - nothing here depends
        // on gtid - so no thread is left waiting at a barrier.
        if (cullOn && roto_box_out_of_reach(objBox, grpBox[qRow * G + pBase / ROTO_GROUP_POINTS],
                                            sharpness, ROTO_SAT_K_GRAD)) {
            continue;
        }

        const uint p = pBase + gtid.x;
        // an entry with no samples has no curve: nothing to scan, nothing to emit
        const bool active = p < (uint)P && S > 0;

        const uint oq = qRow * (uint)P + p;    // the gather that used to be five separate nodes
        const uint o  = f * (uint)P + p;       // own is (E,P), indexed by the entry itself

        float px = 0.0f;
        float py = 0.0f;
        if (active) {
            px = ptsAll[oq * 2u];
            py = ptsAll[oq * 2u + 1u];
        }

        // the points of this chunk that can have a gradient at all
        bool live = active;
        if (reach) { live = live && roto_point_in_reach(px, py, objBox, reachM); }
        if (cullOn && live) { live = dlduAll[oq] != 0.0f; }

        // ---- the scan: nearest segment and inside/outside, fused ----
        float bestD2;
        int bestIdx;
        int crossings;
        if (cull) {
            float4 wb;
            float4 pb;
            roto_cull_boxes(gtid.x, px, py, live, wb, pb);
            // no live point in the whole chunk (group-uniform): nothing to scan, nothing to emit
            if (roto_box_empty(pb)) { continue; }
            roto_culled_scan(curveF, S, px, py, live, R, wb, pb, gtid.x, (segCull & 2) != 0, bestD2, bestIdx, crossings);
        } else {
            roto_brute_scan(curveF, S, px, py, live, gtid.x, bestD2, bestIdx, crossings);
        }

        // saturated: no segment within R. The brute scan always has a nearest one, so this only
        // happens on the culled path - where bestIdx then means nothing.
        const bool saturated = cull && !(bestD2 < R * R);

        // ---- the closed form ------------------------------------------------------------------
        int s0 = 0;
        int s1 = 0;
        float4 dp = float4(0.0f, 0.0f, 0.0f, 0.0f);   // dp0x, dp0y, dp1x, dp1y
        bool emit = false;

        if (live && saturated) {
            // No gradient: occ * (1 - occ) is exactly 0 here. The own term's VALUE still counts
            // the point, at the saturated occupancy - exactly 0 outside, exactly 1 inside.
            if (ext == 0) {
                const bool ins = (crossings & 1) != 0;
                const float occ = 1.0f / (1.0f + exp(sharpness * (ins ? -R : R)));
                const uint ownV = roto_load_u8(own, o);
                const bool wpos = roto_f16_positive(roto_load_f16_bits(wgtAll, oq));
                float ow = (ownV == 0u && roto_load_u8(tgtAll, oq) > 0u) ? neighborWtBuf[0] : 1.0f;
                if (!wpos || roto_load_u8(present, f) == 0u) { ow = 0.0f; }
                const float resid = occ - (float)ownV;
                lossAcc += ow * resid * resid;
            }
        } else if (live) {
            // Re-read the winning segment rather than carrying it out of the scan. Four floats out
            // of cache, and it keeps this block textually identical to the gathered formulation in
            // refine_graph.occupancy - which is the thing it was verified against.
            s0 = bestIdx;
            s1 = s0 + 1;
            if (s1 >= S) { s1 = 0; }

            const float ax = curves[curveF + (uint)s0 * 2u];
            const float ay = curves[curveF + (uint)s0 * 2u + 1u];
            const float bx = curves[curveF + (uint)s1 * 2u];
            const float by = curves[curveF + (uint)s1 * 2u + 1u];

            const float ex = bx - ax;
            const float ey = by - ay;
            const float segLen2 = ex * ex + ey * ey;
            const float len2 = segLen2 < ROTO_SEG_LEN2_MIN ? ROTO_SEG_LEN2_MIN : segLen2;
            const float wx = px - ax;
            const float wy = py - ay;
            const float tRaw = (wx * ex + wy * ey) / len2;
            const float tc = clamp(tRaw, 0.0f, 1.0f);
            const float rx = px - (ax + tc * ex);
            const float ry = py - (ay + tc * ey);
            const float d2 = rx * rx + ry * ry;
            const float dist = sqrt(d2 < ROTO_DIST_EPS ? ROTO_DIST_EPS : d2);
            const bool ins = (crossings & 1) != 0;
            const float occ = 1.0f / (1.0f + exp(sharpness * (ins ? -dist : dist)));

            // ---- dL/docc: ONE of the two fit terms ----
            float dOcc;
            if (ext != 0) {
                // log(1 - x), NOT log1p(-x). This cancels against a log1m_tot produced by pass 1,
                // and bfx::roto_UnionForward spells it the same way. A different spelling here
                // leaves behind exactly the residue the subtraction exists to remove.
                const float occC = occ > ROTO_OCC_MAX ? ROTO_OCC_MAX : occ;
                dOcc = dlduAll[oq] * exp(log1mAll[oq] - log(1.0f - occC));
                // lossAcc is untouched, so ext mode contributes nothing to own_loss - no branch
                // needed for it, and no stale value either.
            } else {
                const uint ownV = roto_load_u8(own, o);
                // `wgt > 0` is the ONLY thing the loss ever asks of the weight, so this never
                // converts a half to float - see roto_shader_util.h.
                const bool wpos = roto_f16_positive(roto_load_f16_bits(wgtAll, oq));

                float ow = (ownV == 0u && roto_load_u8(tgtAll, oq) > 0u) ? neighborWtBuf[0] : 1.0f;
                if (!wpos || roto_load_u8(present, f) == 0u) { ow = 0.0f; }

                // the same residual the gradient is built from, squared - _own_term's summand
                const float resid = occ - (float)ownV;
                lossAcc += ow * resid * resid;
                dOcc = ow * 2.0f * resid * ownWtBuf[0] / ownTotalBuf[0];
            }

            // ---- backward through the rasterizer ----
            const float dSigned = dOcc * occ * (1.0f - occ) * (-sharpness);
            const float dDist = ins ? -dSigned : dSigned;
            // clamp_min's backward, INCLUSIVE at equality - torch passes gradient where
            // input >= min, and a strict > here would differ exactly where a query point lands on
            // the curve
            const float dD2 = (d2 >= ROTO_DIST_EPS) ? dDist * 0.5f / dist : 0.0f;
            const float dprojx = -2.0f * rx * dD2;
            const float dprojy = -2.0f * ry * dD2;

            // clamp(0,1)'s backward, inclusive at BOTH ends for the same reason
            float gT = dprojx * ex + dprojy * ey;
            if (tRaw < 0.0f || tRaw > 1.0f) { gT = 0.0f; }

            const float kk = gT / len2;
            const float maskL = (segLen2 >= ROTO_SEG_LEN2_MIN) ? 1.0f : 0.0f;
            const float dwx = kk * ex;
            const float dwy = kk * ey;
            // t_raw = (w.seg)/L, and seg appears in the numerator AND, through |seg|^2, in L
            const float dsegx = kk * (wx - 2.0f * tRaw * ex * maskL);
            const float dsegy = kk * (wy - 2.0f * tRaw * ey * maskL);

            // w = pts - p0 and seg = p1 - p0, so both subtract from p0
            dp.x = (1.0f - tc) * dprojx - dwx - dsegx;
            dp.y = (1.0f - tc) * dprojy - dwy - dsegy;
            dp.z = tc * dprojx + dsegx;
            dp.w = tc * dprojy + dsegy;
            // A point whose four contributions are all exactly zero has nothing to add - and there
            // are many: a saturated point's dOcc underflows to a true 0. Adding them would still
            // cost each a turn in the aggregation below.
            emit = dp.x != 0.0f || dp.y != 0.0f || dp.z != 0.0f || dp.w != 0.0f;
        }

        // ---- level 1: wave aggregation --------------------------------------------------------
        // Called OUTSIDE the `if (active)` above, on purpose: the loop's conditions are wave-wide
        // reductions, so every lane of the wave has to reach them. Inactive lanes enter with
        // emit == false and drop out on the first iteration without contributing.
#if ROTO_OGA_WAVE
        {
            bool done = !emit;
            [loop]
            while (WaveActiveAnyTrue(!done)) {
                // WaveActiveMin over a sentinel picks a key that some not-yet-done lane holds.
                // WaveReadLaneFirst cannot be used for this - it reads the lowest lane active in
                // CONTROL FLOW, which here includes the lanes that are already done.
                const int key = WaveActiveMin(done ? 0x7FFFFFFF : s0);
                const bool match = !done && (s0 == key);

                const float4 sum = float4(
                    WaveActiveSum(match ? dp.x : 0.0f),
                    WaveActiveSum(match ? dp.y : 0.0f),
                    WaveActiveSum(match ? dp.z : 0.0f),
                    WaveActiveSum(match ? dp.w : 0.0f));

                // exactly one lane of the matching set writes
                if (match && WavePrefixCountBits(match) == 0u) {
                    int k1 = key + 1;
                    if (k1 >= S) { k1 = 0; }
                    if (useSlab != 0) {
                        roto_oga_slab_add((uint)key * 2u,      sum.x);
                        roto_oga_slab_add((uint)key * 2u + 1u, sum.y);
                        roto_oga_slab_add((uint)k1  * 2u,      sum.z);
                        roto_oga_slab_add((uint)k1  * 2u + 1u, sum.w);
                    } else {
                        roto_oga_partial_add(rowBase + (uint)key * 2u,      sum.x);
                        roto_oga_partial_add(rowBase + (uint)key * 2u + 1u, sum.y);
                        roto_oga_partial_add(rowBase + (uint)k1  * 2u,      sum.z);
                        roto_oga_partial_add(rowBase + (uint)k1  * 2u + 1u, sum.w);
                    }
                }
                done = done || match;
            }
        }
#else
        if (emit) {
            if (useSlab != 0) {
                roto_oga_slab_add((uint)s0 * 2u,      dp.x);
                roto_oga_slab_add((uint)s0 * 2u + 1u, dp.y);
                roto_oga_slab_add((uint)s1 * 2u,      dp.z);
                roto_oga_slab_add((uint)s1 * 2u + 1u, dp.w);
            } else {
                roto_oga_partial_add(rowBase + (uint)s0 * 2u,      dp.x);
                roto_oga_partial_add(rowBase + (uint)s0 * 2u + 1u, dp.y);
                roto_oga_partial_add(rowBase + (uint)s1 * 2u,      dp.z);
                roto_oga_partial_add(rowBase + (uint)s1 * 2u + 1u, dp.w);
            }
        }
#endif

        // the next p-chunk's scan rewrites the scan scratch, so nothing may still be reading it
        GroupMemoryBarrierWithGroupSync();
    }

    // ---- level 3: flush this block's private partial row -------------------------------------
    // PLAIN STORES, not atomics: the row belongs to this block alone. Zeros are written too, so
    // the reduce can sum unconditionally and nothing has to be cleared beforehand.
    if (useSlab != 0) {
        GroupMemoryBarrierWithGroupSync();
        for (uint i = gtid.x; i < slots; i += ROTO_OGA_BLOCK) {
            partials.Store((rowBase + i) * 4u, slab[i]);
        }
    }

    // ---- the own term's value: block tree reduce, then one store ------------------------------
    // NOT scaled by ownWeight/ownTotal here. roto_occ_grad.cu applies the scale per block because
    // it has no second pass to apply it in; this does, so the scale happens once at the end in the
    // reduce - which is _own_term's own sum-then-scale order, and therefore very slightly closer
    // to the reference than the CUDA kernel is.
    if (ext != 0) {
        // no own term in ext mode: the partial is the zero it would have summed to
        if (gtid.x == 0) { partials.Store((rowBase + slots) * 4u, 0u); }
        return;
    }
    GroupMemoryBarrierWithGroupSync();
    red[gtid.x] = lossAcc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = ROTO_OGA_BLOCK / 2u; s > 0u; s >>= 1) {
        if (gtid.x < s) { red[gtid.x] += red[gtid.x + s]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gtid.x == 0) {
        partials.Store((rowBase + slots) * 4u, asuint(red[0]));
    }
}
