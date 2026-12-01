#pragma once

// Shared C++ helpers for the roto ops. Kept out of d3d_util.h so the roto port adds files rather
// than editing ones every other bfx op already compiles against.

#include <map>
#include <memory>
#include <mutex>
#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

namespace bfx_ops {
namespace roto {

// A PROCESS-LIFETIME CACHE OF COMPILED SHADERS, and the single most important thing in this port
// for performance.
//
// WHY IT HAS TO EXIST. Our kernels are registered with MLOperatorKernelOptions::None, and they
// have to be: AbiCustomRegistry::RegisterOperatorKernel rejects AllowDynamicInputShapes combined
// with a shape inferrer (E_INVALIDARG), and these ops need a shape inferrer to size their outputs.
// None sets requiresInputShapesAtCreation, and AbiOpKernel::Compute then does this
// (MLOperatorAuthorImpl.cpp, "In the edge case that the input size is changing across
// invocations"): if the input shapes differ from the ones the kernel instance was built with, it
// constructs an ENTIRE NEW KERNEL for that one call and throws it away afterwards.
//
// For the refine graphs that is not an edge case, it is every call - they are dynamic in F, P, S,
// Q, N and K, and refine drives them in a loop over a changing batch. So a constructor that
// creates a root signature and a compute PSO would do so on every single iteration, and PSO
// creation is milliseconds.
//
// Root signatures and PSOs depend ONLY on the shader, never on the shapes, so they can outlive the
// kernel instance. Keyed on the bytecode pointer, which is a unique per-shader address in the
// binary, and on the device, since D3D12 objects belong to one. Nothing here is per-shape: any
// scratch a kernel needs must come from IMLOperatorKernelContext::AllocateTemporaryData at Compute
// time instead, never from the constructor.
inline std::shared_ptr<ComputeShader> cachedShader(
    ComPtr<ID3D12Device> device,
    const ComputeShaderConfig& cfg)
{
    using Key = std::pair<ID3D12Device*, const void*>;
    static std::mutex s_mutex;
    static std::map<Key, std::shared_ptr<ComputeShader>> s_cache;

    const Key key{device.Get(), cfg.bytecode};

    std::lock_guard<std::mutex> lock(s_mutex);
    auto it = s_cache.find(key);
    if (it != s_cache.end())
    {
        return it->second;
    }
    auto shader = std::make_shared<ComputeShader>(device, cfg);
    s_cache.emplace(key, shader);
    return shader;
}

// ceil(a / b) for positive values, as a dispatch grid dimension.
inline uint32_t gridFor(int64_t count, int64_t blockSize)
{
    if (count <= 0) { return 0; }
    return static_cast<uint32_t>((count + blockSize - 1) / blockSize);
}

// D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION. CUDA allows 2^31-1 on x and 65535 on y/z;
// D3D12 caps ALL THREE at 65535, so a dimension that was safe in the CUDA kernel is not
// automatically safe here. Checked rather than clamped: silently dispatching a smaller grid would
// leave part of the output holding whatever the allocator handed back.
constexpr uint32_t kMaxThreadGroupsPerDimension = 65535;

inline void checkDispatchGrid(uint32_t x, uint32_t y, const char* what)
{
    ML_CHECK_VALID_ARGUMENT(
        x <= kMaxThreadGroupsPerDimension && y <= kMaxThreadGroupsPerDimension,
        "roto: dispatch grid exceeds the D3D12 limit of 65535 thread groups per dimension");
    (void)what;
}

// ---- the ALL-OBJECTS ops (roto_UnionForwardAll / roto_OccGradAll) ---------------------------

// one run of query points per grp_box entry - ROTO_GROUP_POINTS in roto_all_shader_util.h
constexpr uint32_t kGroupPoints = 256;

// BFX_ROTO_NO_GROUP_CULL=1 tells the shaders not to read grp_box / ent_box: every entry is scanned
// for every run. Same switch, same meaning, as cullGroups() in the ml_sdk repo's
// src/Backend/ort/customops/roto_all_objects_ort.hpp - an A/B, the results are identical.
inline bool cullGroups()
{
    static const bool on = [] {
        char v[8] = {};
        const DWORD n = GetEnvironmentVariableA("BFX_ROTO_NO_GROUP_CULL", v, sizeof(v));
        return !(n > 0 && n < sizeof(v) && v[0] == '1');
    }();
    return on;
}

// THE SEGMENT CULL (roto_culled_scan.h): whether a call whose longest curve has Smax samples gets
// the culled nearest-segment scan instead of the brute one. The culled scan is exact, so this only
// moves time. It costs a dozen group barriers per (entry, run of points) where the brute one costs
// two, so there is a curve length below which it does not pay - and where that is depends on how
// much the group cull has already thrown away. Measured on a GTX 1060 (Rotoscoping plugin suite):
//   union          always pays, even at 32 samples
//   gradient, own  always pays (own mode has no group cull: every run scans every entry)
//   gradient, ext  pays from ~100 samples (at sharpness 1 the gradient's radius is 90 px, so a
//                  run of points keeps many candidates): 98 samples 1.55 s culled vs 1.85 s brute,
//                  64 samples 15.3 s vs 12.9 s, 32 samples 11.7 s vs 8.6 s
// BFX_ROTO_NO_SEG_CULL=1 turns it off (the ml_sdk CUDA kernels' switch, same meaning);
// BFX_ROTO_DML_SEG_CULL_MIN_S=<n> sets one threshold for all three, for measuring.
enum class SegCullUse { Union, GradOwn, GradExt };

inline bool segCull(SegCullUse use, uint32_t Smax)
{
    // -1: no override
    static const int forced = [] {
        char b[16] = {};
        DWORD n = GetEnvironmentVariableA("BFX_ROTO_NO_SEG_CULL", b, sizeof(b));
        if (n > 0 && n < sizeof(b) && b[0] == '1') { return 0; }
        n = GetEnvironmentVariableA("BFX_ROTO_DML_SEG_CULL_MIN_S", b, sizeof(b));
        if (n > 0 && n < sizeof(b)) { return std::max(1, atoi(b)); }
        return -1;
    }();
    // the segment index lives in 16 bits of a candidate list entry (ROTO_CULL_MAX_S)
    if (forced == 0 || Smax > 65535u) { return false; }
    const uint32_t minS = forced > 0 ? static_cast<uint32_t>(forced)
                                     : (use == SegCullUse::GradExt ? 96u : 1u);
    return Smax >= minS;
}

// roto_OccGradAll's GRID WIDTH. The grid is (blocksX, E) and each block strides over the runs of
// points, so any width is the same result; what it moves is how many thread groups are launched.
// Launching is not free - measured on a GTX 1060 about 0.4 ns per thread, and at the old fixed
// width of 64 a 720-entry batch launched 46,000 groups (11.8M threads) a call, most of them with
// every chunk culled: 3.6 s of a 39 s fit. A couple of thousand groups keep any GPU busy, so the
// width is whatever gives about that many: 12 objects x 60 frames 27.1 s at 8, 26.8 s at 2-4,
// 27.2 s at 1 (30.4 s at 64); 2 objects x 40 frames 35.3-35.5 s at 4-16, 37.5 s at 1 (37.0 s at 64).
// BFX_ROTO_DML_BLOCKS_X=<n> forces a width, for measuring on another card.
constexpr uint32_t kGradTargetGroups = 2048;

inline uint32_t gradBlocksX(uint32_t E, uint32_t runs, uint32_t maxBlocksX)
{
    static const int forced = [] {
        char b[16] = {};
        const DWORD n = GetEnvironmentVariableA("BFX_ROTO_DML_BLOCKS_X", b, sizeof(b));
        return (n > 0 && n < sizeof(b)) ? std::max(1, atoi(b)) : 0;
    }();
    const uint32_t want = forced > 0 ? static_cast<uint32_t>(forced)
                                     : (kGradTargetGroups + E - 1) / std::max(E, 1u);
    return std::max(1u, std::min(std::min(want, maxBlocksX), std::max(runs, 1u)));
}

// The shaders' segCull constant: 0 = the brute scan, 1 = the culled scan, + 2 = with the
// nearest-distance bound in its per-warp walk (roto_culled_scan.h). BFX_ROTO_NO_NEAR_BOUND=1 leaves
// the bound out - the same result, for an A/B (the ml_sdk CUDA / Metal kernels' switch).
//
// The bound is for the GRADIENT. Its radius is 88.75 / sharpness, so there is a lot to drop; the
// union's is 24 / sharpness, and there the extra pass and barrier cost a little more than they
// save (GTX 1060: union phase 11.0 -> 11.2 s on 12 objects, 13.2 -> 13.4 s on long curves).
inline int scanFlags(bool culled, bool gradient)
{
    static const bool noBound = [] {
        char b[8] = {};
        const DWORD n = GetEnvironmentVariableA("BFX_ROTO_NO_NEAR_BOUND", b, sizeof(b));
        return n > 0 && n < sizeof(b) && b[0] == '1';
    }();
    return culled ? (1 | ((gradient && !noBound) ? 2 : 0)) : 0;
}

struct AllShapes { uint32_t Q, P, E, Smax; };

// the checks both ops share: curves (E,Smax,2), points (Q,P,2), ent (E,2), ent_box (E,4),
// grp_box (Q, ceil(P/256), 4) - checkShapes in roto_all_objects_ort.hpp
inline AllShapes checkAllShapes(
    const std::vector<uint32_t>& cs,
    const std::vector<uint32_t>& ps,
    const std::vector<uint32_t>& es,
    const std::vector<uint32_t>& bs,
    const std::vector<uint32_t>& gs)
{
    ML_CHECK_VALID_ARGUMENT(cs.size() == 3 && cs[2] == 2, "roto all-objects op: expected rank-3 curves (E,Smax,2)");
    ML_CHECK_VALID_ARGUMENT(ps.size() == 3 && ps[2] == 2, "roto all-objects op: expected rank-3 points (Q,P,2)");
    ML_CHECK_VALID_ARGUMENT(es.size() == 2 && es[0] == cs[0] && es[1] == 2,
                            "roto all-objects op: ent must be (E,2), one row per curve");
    ML_CHECK_VALID_ARGUMENT(bs.size() == 2 && bs[0] == cs[0] && bs[1] == 4,
                            "roto all-objects op: ent_box must be (E,4), one row per curve");
    ML_CHECK_VALID_ARGUMENT(gs.size() == 3 && gs[0] == ps[0] &&
                            gs[1] == (ps[1] + kGroupPoints - 1) / kGroupPoints && gs[2] == 4,
                            "roto all-objects op: grp_box must be (Q, ceil(P/256), 4)");
    return {ps[0], ps[1], cs[0], cs[1]};
}

// CopyBufferRegion between two tensors that are in the COMMON state, as every operator input and
// output is on entry (d3d_util.h::copyBufferRegion assumes UNORDERED_ACCESS instead).
inline void copyCommonBuffer(
    ComPtr<ID3D12GraphicsCommandList> commandList,
    ComPtr<ID3D12Resource> dst,
    ComPtr<ID3D12Resource> src,
    size_t bytes)
{
    resourceBarrier(commandList, src, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    resourceBarrier(commandList, dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    commandList->CopyBufferRegion(dst.Get(), 0, src.Get(), 0, bytes);
    resourceBarrier(commandList, src, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    resourceBarrier(commandList, dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
}

} // namespace roto
} // namespace bfx_ops
