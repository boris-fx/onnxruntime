#ifndef BFX_HLSL_ROTO_CULLED_SCAN
#define BFX_HLSL_ROTO_CULLED_SCAN

// THE NEAREST-SEGMENT SCAN, CULLED - the HLSL port of rotoCulledScan in the ml_sdk repo's
// src/Backend/customops/cuda/roto_culled_scan_cu.h (itself the port of roto.metal's), shared by
// roto_union_forward_all.hlsl and roto_occ_grad_all.hlsl instead of testing every query point
// against every segment. That header carries the reasoning (distance candidates within R + 1,
// MIN-SIDE PARITY, the SPANNING BASE, exactness); this file only says what differs.
//
// Included from the .hlsl files only, AFTER the shader has declared
//     RWStructuredBuffer<float> curves;      // (E,Smax,2)
// which the functions below read directly.
//
// Two levels, as there:
//   1. the group's points get a bbox; each segment is tested against it once, cooperatively, and
//      the survivors are compacted IN ASCENDING SEGMENT ORDER into a group-shared list;
//   2. each run of 32 consecutive threads (a "warp" - 32 raster-adjacent query points) re-filters
//      that list against its own, tighter bbox, and each thread walks the survivors lowest-first -
//      so the strict `<` keeps torch argmin's FIRST minimum.
//
// NO WAVE INTRINSICS. The CUDA kernel does the cooperative steps with warp ballots and shuffles,
// which rely on a warp being exactly threads 32k .. 32k+31. HLSL promises nothing of the kind -
// the wave size is the driver's, and so is which threads share a wave - so every cooperative step
// here goes through groupshared memory instead: bit masks built with InterlockedOr, counters with
// InterlockedAdd, a group barrier, then countbits / firstbitlow where CUDA has __popc / __ffs.
// The "warp" is therefore purely an index range, gtid.x >> 5, and the result is the same on any
// device.
//
// REQUIRES a 256-thread group (numthreads(256,1,1)): one group = one run of 256 query points.
#define ROTO_CULL_BLOCK 256
#define ROTO_CULL_WARPS 8
#ifndef ROTO_CULL_CAP
#define ROTO_CULL_CAP   1024       // candidate list entries per group, a multiple of 32
#endif
#define ROTO_CULL_MASK_WORDS (ROTO_CULL_WARPS * (ROTO_CULL_CAP / 32))
#define ROTO_CULL_MAX_S 65535      // the segment index lives in 16 bits of an entry
#define ROTO_CULL_TILE  256        // segments staged per pass by the brute scan

// GROUPSHARED IS WHAT LIMITS HOW MANY GROUPS A GPU RUNS AT ONCE, so this scratch is kept small and
// the tile arrays do double duty: roto_cull_boxes stages the group's points in them (it is done
// with them before any scan starts), and a shader may borrow rcTileX after its last scan.
//
// tile[k] is polygon point s0 + k, with ONE EXTRA staged: a tile of n points describes only n-1
// complete segments, and the polygon is closed, so the last tile's halo wraps to point 0.
groupshared float rcTileX[ROTO_CULL_TILE + 1];
groupshared float rcTileY[ROTO_CULL_TILE + 1];
groupshared float4 rcWarpBox[ROTO_CULL_WARPS];
groupshared uint  rcCnt[5];                                     // nR, nL, bR, bL, nD
groupshared uint  rcFlag[ROTO_CULL_WARPS];                      // one compaction chunk's want bits
groupshared uint  rcList[ROTO_CULL_CAP];
groupshared uint  rcListLen;
groupshared uint  rcBase;
groupshared uint  rcWarpD[ROTO_CULL_WARPS * (ROTO_CULL_CAP / 32)];   // per warp, over the list
groupshared uint  rcWarpP[ROTO_CULL_WARPS * (ROTO_CULL_CAP / 32)];
groupshared uint  rcWarpBase[ROTO_CULL_WARPS];
groupshared uint  rcWarpDc[ROTO_CULL_WARPS];                    // nearest-distance bound: min dc^2, as bits

// boxes are x0,y0,x1,y1
float4 roto_seg_box(float ax, float ay, float bx, float by)
{
    return float4(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by));
}

// distance candidate: the segment's bbox grown by m overlaps the points' bbox g
bool roto_dist_cand(float4 s, float m, float4 g)
{
    return (s.x - m <= g.z) && (s.z + m >= g.x) && (s.y - m <= g.w) && (s.w + m >= g.y);
}

// parity class against the points' bbox g for one ray side: 0 = crosses no point's ray,
// 1 = crosses EVERY point's ray, 2 = has to be tested per point. The 1 px margins cover the
// crossing abscissa's rounding: it lies within the segment's own x range up to that.
int roto_par_class(float4 s, float4 g, bool left)
{
    if (!((s.y <= g.w) && (s.w >= g.y))) { return 0; }
    const bool span = (s.y <= g.y) && (s.w > g.w);
    if (!left) {
        if (!(s.z >= g.x - 1.0f)) { return 0; }
        if (span && (s.x > g.z + 1.0f)) { return 1; }
    } else {
        if (!(s.x <= g.z + 1.0f)) { return 0; }
        if (span && (s.z < g.x - 1.0f)) { return 1; }
    }
    return 2;
}

float4 roto_load_seg_box(uint curveF, int s, int S)
{
    const int s1 = (s + 1 == S) ? 0 : s + 1;
    return roto_seg_box(curves[curveF + (uint)s * 2u],  curves[curveF + (uint)s * 2u + 1u],
                        curves[curveF + (uint)s1 * 2u], curves[curveF + (uint)s1 * 2u + 1u]);
}

// The bboxes the culled scan tests against: this thread's warp's points (wb) and the whole
// group's (gb) - of the threads that pass `live`, which is what lets a caller leave out points it
// already knows take no part. Both come out empty (x0 > x1) where there is no such point.
// EVERY THREAD OF THE GROUP MUST CALL IT - it has barriers.
void roto_cull_boxes(uint tid, float px, float py, bool live, out float4 wb, out float4 gb)
{
    // a point that is not live is staged as FLT_MAX in x, which no query coordinate is
    rcTileX[tid] = live ? px : ROTO_FLT_MAX;
    rcTileY[tid] = py;
    GroupMemoryBarrierWithGroupSync();

    const uint wp = tid >> 5;
    wb = float4(ROTO_FLT_MAX, ROTO_FLT_MAX, -ROTO_FLT_MAX, -ROTO_FLT_MAX);
    for (uint j = wp * 32u; j < wp * 32u + 32u; j++) {
        const float x = rcTileX[j];
        const float y = rcTileY[j];
        if (x != ROTO_FLT_MAX) {
            wb.x = min(wb.x, x); wb.y = min(wb.y, y); wb.z = max(wb.z, x); wb.w = max(wb.w, y);
        }
    }
    if ((tid & 31u) == 0u) { rcWarpBox[wp] = wb; }
    GroupMemoryBarrierWithGroupSync();

    gb = rcWarpBox[0];
    for (uint i = 1; i < ROTO_CULL_WARPS; i++) {
        const float4 b = rcWarpBox[i];
        gb.x = min(gb.x, b.x); gb.y = min(gb.y, b.y); gb.z = max(gb.z, b.z); gb.w = max(gb.w, b.w);
    }
    GroupMemoryBarrierWithGroupSync();
}

// The BRUTE scan, every point against every segment - the reference the culled one equals, and its
// stand-in where there is no saturation radius, the curve is short, or the list overflows.
// EVERY THREAD OF THE GROUP MUST CALL IT.
void roto_brute_scan(uint curveF, int S, float px, float py, bool active, uint tid,
                     out float bestD2, out int bestIdx, out int crossings)
{
    bestD2 = ROTO_FLT_MAX;
    bestIdx = 0;
    crossings = 0;
    for (int s0 = 0; s0 < S; s0 += ROTO_CULL_TILE) {
        const int n = min(ROTO_CULL_TILE, S - s0);

        for (uint k = tid; k <= (uint)n; k += ROTO_CULL_BLOCK) {
            int src = s0 + (int)k;
            if (src >= S) { src -= S; }     // the closing wrap
            rcTileX[k] = curves[curveF + (uint)src * 2u];
            rcTileY[k] = curves[curveF + (uint)src * 2u + 1u];
        }
        GroupMemoryBarrierWithGroupSync();

        if (active) {
            for (int k = 0; k < n; k++) {
                const float ax = rcTileX[k];
                const float ay = rcTileY[k];
                const float bx = rcTileX[k + 1];
                const float by = rcTileY[k + 1];

                const float ex = bx - ax;
                const float ey = by - ay;
                float len2 = ex * ex + ey * ey;
                if (len2 < ROTO_SEG_LEN2_MIN) { len2 = ROTO_SEG_LEN2_MIN; }

                float t = ((px - ax) * ex + (py - ay) * ey) / len2;
                t = clamp(t, 0.0f, 1.0f);

                const float dx = px - (ax + t * ex);
                const float dy = py - (ay + t * ey);
                const float d2 = dx * dx + dy * dy;

                // STRICTLY less, scanning s ascending, so the FIRST minimum wins - torch's argmin.
                // Ties are not cosmetic: they send the gradient to DIFFERENT control points.
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestIdx = s0 + k;
                }

                // crossing-number parity, same pass
                if ((ay > py) != (by > py)) {
                    const float xc = ax + (py - ay) * (bx - ax) / ((by - ay) + ROTO_CROSS_EPS);
                    if (px < xc) { crossings++; }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// The culled scan for one group's points: this thread's nearest segment (first minimum, only
// meaningful when bestD2 < R^2) and its crossing parity (only the low bit means anything).
// wb, gb: roto_cull_boxes' for these points. EVERY THREAD OF THE GROUP MUST CALL IT - it is full
// of barriers - inactive ones included. Every branch around a barrier is on a group-wide value.
void roto_culled_scan(uint curveF, int S, float px, float py, bool active, float R,
                      float4 wb, float4 gb, uint tid, bool nearBound,
                      out float bestD2, out int bestIdx, out int crossings)
{
    const uint lane = tid & 31u;
    const uint wp = tid >> 5;
    bestD2 = ROTO_FLT_MAX;
    bestIdx = 0;
    crossings = 0;
    const float m = R + 1.0f;

    // ---- pass 1: which ray side has fewer per-point parity candidates for this group, and
    // whether the group needs pass 2 at all ----
    if (tid < 5u) { rcCnt[tid] = 0u; }
    GroupMemoryBarrierWithGroupSync();
    {
        uint nR = 0u, nL = 0u, bR = 0u, bL = 0u, nD = 0u;
        for (int s = (int)tid; s < S; s += ROTO_CULL_BLOCK) {
            const float4 sb = roto_load_seg_box(curveF, s, S);
            const int cR = roto_par_class(sb, gb, false);
            const int cL = roto_par_class(sb, gb, true);
            nR += cR == 2 ? 1u : 0u;
            nL += cL == 2 ? 1u : 0u;
            bR += cR == 1 ? 1u : 0u;
            bL += cL == 1 ? 1u : 0u;
            nD += roto_dist_cand(sb, m, gb) ? 1u : 0u;
        }
        if (nR != 0u) { InterlockedAdd(rcCnt[0], nR); }
        if (nL != 0u) { InterlockedAdd(rcCnt[1], nL); }
        if (bR != 0u) { InterlockedAdd(rcCnt[2], bR); }
        if (bL != 0u) { InterlockedAdd(rcCnt[3], bL); }
        if (nD != 0u) { InterlockedAdd(rcCnt[4], nD); }
    }
    GroupMemoryBarrierWithGroupSync();
    const uint totR = rcCnt[0];
    const uint totL = rcCnt[1];
    const uint totBR = rcCnt[2];
    const uint totBL = rcCnt[3];
    const uint totD = rcCnt[4];
    // everyone has its totals before anything below (or a next call) rewrites the scratch
    GroupMemoryBarrierWithGroupSync();

    const bool left = totL < totR;
    if (totD == 0u && (left ? totL : totR) == 0u) {
        // nothing within reach: saturated, parity = the base (group-uniform branch)
        crossings = (int)(left ? totBL : totBR);
        return;
    }

    // ---- pass 2: the group's candidate list, compacted in ASCENDING segment order ----
    // entry = segment | 1<<16 distance candidate | 1<<17 per-point parity candidate; segments that
    // cross every point's ray are counted into the group's base instead
    if (tid == 0u) { rcListLen = 0u; rcBase = 0u; }
    uint baseLocal = 0u;
    for (int c0 = 0; c0 < S; c0 += ROTO_CULL_BLOCK) {
        if (tid < (uint)ROTO_CULL_WARPS) { rcFlag[tid] = 0u; }
        GroupMemoryBarrierWithGroupSync();

        const int s = c0 + (int)tid;
        uint entry = 0u;
        bool want = false;
        if (s < S) {
            const float4 sb = roto_load_seg_box(curveF, s, S);
            const bool d = roto_dist_cand(sb, m, gb);
            const int pc = roto_par_class(sb, gb, left);
            baseLocal += pc == 1 ? 1u : 0u;
            want = d || pc == 2;
            entry = (uint)s | (d ? (1u << 16) : 0u) | (pc == 2 ? (1u << 17) : 0u);
        }
        if (want) { InterlockedOr(rcFlag[wp], 1u << lane); }
        GroupMemoryBarrierWithGroupSync();

        uint off = rcListLen;
        uint all = 0u;
        for (uint i = 0; i < (uint)ROTO_CULL_WARPS; i++) {
            const uint c = countbits(rcFlag[i]);
            if (i < wp) { off += c; }
            all += c;
        }
        const uint pre = countbits(rcFlag[wp] & ((1u << lane) - 1u));
        if (want && off + pre < (uint)ROTO_CULL_CAP) { rcList[off + pre] = entry; }
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u) { rcListLen += all; }
    }
    if (baseLocal != 0u) { InterlockedAdd(rcBase, baseLocal); }
    // the per-warp scratch of level 2, zeroed under the same barrier
    for (uint z = tid; z < (uint)ROTO_CULL_MASK_WORDS; z += ROTO_CULL_BLOCK) {
        rcWarpD[z] = 0u;
        rcWarpP[z] = 0u;
    }
    if (tid < (uint)ROTO_CULL_WARPS) { rcWarpBase[tid] = 0u; rcWarpDc[tid] = 0x7F7FFFFFu; }
    GroupMemoryBarrierWithGroupSync();
    const uint groupBase = rcBase;
    const uint n = rcListLen;   // group-uniform

    if (n > (uint)ROTO_CULL_CAP) {
        // ---- overflow: the brute loop - exact, only slower ----
        roto_brute_scan(curveF, S, px, py, active, tid, bestD2, bestIdx, crossings);
    } else {
        // ---- per warp: re-filter against THIS warp's bbox ----
        // thread (wp, lane) classifies list entries lane, lane + 32, ...; entry e's verdict is bit
        // (e & 31) = lane of the warp's word e >> 5
        //
        // THE NEAREST-DISTANCE BOUND (first in the Metal port, roto.metal; roto_culled_scan_cu.h has
        // the same). R is where the term saturates - 88.75 px for the gradient at sharpness 1 - so
        // "within R of the warp's box" is most of a small shape. But a segment can only be some
        // point's NEAREST if no other is closer: take the listed candidate closest to the box's
        // centre, at distance dc. Every point of the box is within dc + (half the box's diagonal)
        // of it, so a segment whose bbox is farther than U = dc + halfdiag + 1 from the box is at
        // least 1 px farther from every one of its points - never the minimum, never a tie.
        // Distance candidates are taken within min(R + 1, U). A point whose nearest is beyond R is
        // still saturated; parity candidates are untouched. It costs one more pass over the list
        // and one more barrier: the warp's minimum goes through groupshared (as bits - a
        // non-negative float orders as its bit pattern).
        float mD = m;
        if (nearBound) {                                   // group-uniform
            if (wb.x <= wb.z) {
                const float ccx = 0.5f * (wb.x + wb.z);
                const float ccy = 0.5f * (wb.y + wb.w);
                float dc2 = ROTO_FLT_MAX;
                for (uint e = lane; e < n; e += 32u) {
                    const uint v = rcList[e];
                    if (((v >> 16) & 1u) != 0u) {
                        const int s = (int)(v & 0xffffu);
                        const int s1 = (s + 1 == S) ? 0 : s + 1;
                        const float ax = curves[curveF + (uint)s * 2u];
                        const float ay = curves[curveF + (uint)s * 2u + 1u];
                        const float ex = curves[curveF + (uint)s1 * 2u] - ax;
                        const float ey = curves[curveF + (uint)s1 * 2u + 1u] - ay;
                        const float len2 = max(ex * ex + ey * ey, ROTO_SEG_LEN2_MIN);
                        const float t = clamp(((ccx - ax) * ex + (ccy - ay) * ey) / len2, 0.0f, 1.0f);
                        const float dx = ccx - (ax + t * ex);
                        const float dy = ccy - (ay + t * ey);
                        dc2 = min(dc2, dx * dx + dy * dy);
                    }
                }
                if (dc2 < ROTO_FLT_MAX) { InterlockedMin(rcWarpDc[wp], asuint(dc2)); }
            }
            GroupMemoryBarrierWithGroupSync();
            const float dcMin2 = asfloat(rcWarpDc[wp]);
            if (dcMin2 < ROTO_FLT_MAX) {
                const float hx = 0.5f * (wb.z - wb.x);
                const float hy = 0.5f * (wb.w - wb.y);
                mD = min(m, sqrt(dcMin2) + sqrt(hx * hx + hy * hy) + 1.0f);
            }
        }

        uint warpBaseLocal = 0u;
        for (uint e = lane; e < n; e += 32u) {
            const uint v = rcList[e];
            const float4 sb = roto_load_seg_box(curveF, (int)(v & 0xffffu), S);
            const bool d = ((v >> 16) & 1u) != 0u && roto_dist_cand(sb, mD, wb);
            const int pc = ((v >> 17) & 1u) != 0u ? roto_par_class(sb, wb, left) : 0;
            warpBaseLocal += pc == 1 ? 1u : 0u;
            const uint w = wp * (uint)(ROTO_CULL_CAP / 32) + (e >> 5);
            if (d)       { InterlockedOr(rcWarpD[w], 1u << lane); }
            if (pc == 2) { InterlockedOr(rcWarpP[w], 1u << lane); }
        }
        if (warpBaseLocal != 0u) { InterlockedAdd(rcWarpBase[wp], warpBaseLocal); }
        GroupMemoryBarrierWithGroupSync();

        // ---- walk the warp's survivors lowest-first ----
        crossings = (int)(groupBase + rcWarpBase[wp]);
        if (active) {
            for (uint c = 0; c * 32u < n; c++) {
                const uint w = wp * (uint)(ROTO_CULL_CAP / 32) + c;
                const uint md = rcWarpD[w];
                const uint mp = rcWarpP[w];
                uint mask = md | mp;
                while (mask != 0u) {
                    const uint k = firstbitlow(mask);
                    mask &= mask - 1u;
                    const int ks = (int)(rcList[c * 32u + k] & 0xffffu);
                    const int ks1 = (ks + 1 == S) ? 0 : ks + 1;
                    const float ax = curves[curveF + (uint)ks * 2u];
                    const float ay = curves[curveF + (uint)ks * 2u + 1u];
                    const float bx = curves[curveF + (uint)ks1 * 2u];
                    const float by = curves[curveF + (uint)ks1 * 2u + 1u];
                    if (((md >> k) & 1u) != 0u) {
                        // the brute loop's expression, verbatim
                        const float ex = bx - ax;
                        const float ey = by - ay;
                        float len2 = ex * ex + ey * ey;
                        if (len2 < ROTO_SEG_LEN2_MIN) { len2 = ROTO_SEG_LEN2_MIN; }
                        float t = ((px - ax) * ex + (py - ay) * ey) / len2;
                        t = clamp(t, 0.0f, 1.0f);
                        const float dx = px - (ax + t * ex);
                        const float dy = py - (ay + t * ey);
                        const float d2 = dx * dx + dy * dy;
                        if (d2 < bestD2) { bestD2 = d2; bestIdx = ks; }
                    }
                    if (((mp >> k) & 1u) != 0u) {
                        if ((ay > py) != (by > py)) {
                            const float xc = ax + (py - ay) * (bx - ax) / ((by - ay) + ROTO_CROSS_EPS);
                            if ((px < xc) != left) { crossings++; }
                        }
                    }
                }
            }
        }
    }
    // a second call in the same shader would rewrite the scratch this one is still reading
    GroupMemoryBarrierWithGroupSync();
}

#endif // BFX_HLSL_ROTO_CULLED_SCAN
