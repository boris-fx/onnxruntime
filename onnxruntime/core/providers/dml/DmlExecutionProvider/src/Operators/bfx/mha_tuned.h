#pragma once

// com.microsoft.MultiHeadAttention for the subset in mha_flash_match.h, choosing between the three
// implementations by measuring them: which is fastest depends on the card (the head-64 shader matches
// DirectML's operator on an RTX 3060 Ti and is 2x slower on a GTX 1080 Ti), so no fixed rule holds.
//
// The first run of a node shape on a device times every candidate on the real inputs, with the GPU
// drained before and after. Each candidate writes the whole output, so that run is still correct.
// What is kept (per process) is the measurement, not the decision: the choice is made again from
// the stats on every run, against the memory ceiling at that moment.
//
// Choice: drop candidates above the memory ceiling, take the fastest of the rest, then accept up to
// slowdownTolerance() more time for the candidate that needs the least memory.
//   BFX_DML_MHA_MAX_MEMORY_MB        ceiling for one node's scratch; default 1/4 of the adapter's budget
//   BFX_DML_MHA_SLOWDOWN_TOLERANCE   percent, default 15
//   BFX_DML_MHA_LOG=1                print the stats and the choice once per shape
//   BFX_DML_MHA_MODE=flash|chunked|stock|hybrid   skip all of this and force one (mha_flash_match.h)

#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

#include <dxgi1_6.h>

#include "mha_flash.h"
#include "mha_chunked.h"
#include "../../BfxSubmitStats.h"

namespace bfx_ops {
namespace mha_tuned {

using namespace mha_flash;

using StockFactory = void(CALLBACK*)(IMLOperatorKernelCreationContext*, IMLOperatorKernel**);

enum Candidate : uint32_t { kFlash = 0, kChunked = 1, kStock = 2, kNumCandidates = 3 };
constexpr const char* kCandidateNames[kNumCandidates] = {"flash", "chunked", "stock"};

struct Stat
{
    bool timed = false;
    double ms = std::numeric_limits<double>::infinity();
};

// device LUID + everything that changes a candidate's cost
using Key = std::tuple<uint32_t, int32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool, uint32_t>;
using Stats = std::array<Stat, kNumCandidates>;

inline std::mutex& statsMutex() { static std::mutex m; return m; }
inline std::map<Key, Stats>& statsCache() { static std::map<Key, Stats> m; return m; }
inline std::map<Key, bool>& logged() { static std::map<Key, bool> m; return m; }

inline double slowdownTolerance()
{
    static const double v = [] {
        const auto s = envValue("BFX_DML_MHA_SLOWDOWN_TOLERANCE");
        return (s.empty() ? 15.0 : std::max(0.0, std::atof(s.c_str()))) / 100.0;
    }();
    return v;
}

inline bool logEnabled()
{
    static const bool v = [] { const auto s = envValue("BFX_DML_MHA_LOG"); return !s.empty() && s != "0"; }();
    return v;
}

// scratch one node may take
inline uint64_t memoryCeilingBytes(ID3D12Device* device)
{
    static const uint64_t forced = [] {
        const auto s = envValue("BFX_DML_MHA_MAX_MEMORY_MB");
        return s.empty() ? 0ull : uint64_t(std::max(1, std::atoi(s.c_str()))) << 20;
    }();
    if (forced) { return forced; }

    static std::mutex m;
    static std::map<std::pair<uint32_t, int32_t>, uint64_t> budgets;
    const LUID luid = device->GetAdapterLuid();
    std::lock_guard<std::mutex> lock(m);
    auto it = budgets.find({luid.LowPart, luid.HighPart});
    if (it == budgets.end())
    {
        uint64_t budget = 4ull << 30;   // if DXGI will not say
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter3> adapter;
        DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
            SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) &&
            SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) && info.Budget)
        {
            budget = info.Budget;
        }
        it = budgets.emplace(std::make_pair(luid.LowPart, luid.HighPart), budget / 4).first;
    }
    return it->second;
}

// The flash shader computes a whole node in ONE dispatch, and a dispatch that runs past the system's TDR delay
// (2 s by default) gets the device removed. Its rate is about 3e11 of these units a second on an RTX 3060 Ti
// (head 128), so the default keeps a dispatch near 0.1 s there and under a second on a card several times slower.
// Nodes that large are where the chunked GEMMs win anyway (12 heads x 128 on that card: from 4860 tokens up).
//   BFX_DML_MHA_FLASH_MAX_WORK   in units of 1e9, default 30
inline uint64_t flashWork(const Config& c) { return uint64_t(c.batch) * c.numHeads * c.seqQ * c.seqKv * c.headDim; }

inline uint64_t flashWorkLimit()
{
    static const uint64_t v = [] {
        const auto s = envValue("BFX_DML_MHA_FLASH_MAX_WORK");
        return uint64_t(s.empty() ? 30 : std::max(1, std::atoi(s.c_str()))) * 1000000000ull;
    }();
    return v;
}

// 4860 keys measured fine (0.26% against CUDA, the same as full precision), 10800 not (4.6%)
constexpr uint32_t kStockMaxKeysHalf = 8192;

// what each candidate allocates for the node, from its shape
inline std::array<uint64_t, kNumCandidates> scratchBytes(const Config& c)
{
    const uint64_t scores = uint64_t(c.batch) * c.numHeads * c.seqQ * c.seqKv * (c.fp16 ? 2 : 4);

    // mha_flash.h: partial outputs only when the keys are split
    const uint32_t groups = roto::gridFor(c.seqQ, kBlockQ) * c.numHeads * c.batch;
    uint64_t flash = 0;
    if (groups < targetGroups())
    {
        const uint32_t splits = std::min(roto::gridFor(targetGroups(), groups), roto::gridFor(c.seqKv, kBlockK));
        if (splits > 1) { flash = uint64_t(splits) * c.batch * c.numHeads * c.seqQ * (c.headDim + 2) * sizeof(float); }
    }
    return {flash, 2 * std::min<uint64_t>(scores, mha_chunked::chunkBudgetBytes(c)), scores};
}

inline Candidate decide(const Stats& stats, const std::array<uint64_t, kNumCandidates>& mem, uint64_t ceiling)
{
    auto usable = [&](uint32_t i) { return stats[i].timed && std::isfinite(stats[i].ms); };

    double fastest = std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < kNumCandidates; i++)
    {
        if (usable(i) && mem[i] <= ceiling) { fastest = std::min(fastest, stats[i].ms); }
    }

    int best = -1;
    for (uint32_t i = 0; i < kNumCandidates; i++)
    {
        if (!usable(i)) { continue; }
        // nothing fits: least memory wins
        const bool inRange = !std::isfinite(fastest) || (mem[i] <= ceiling && stats[i].ms <= fastest * (1.0 + slowdownTolerance()));
        if (!inRange) { continue; }
        if (best < 0 || mem[i] < mem[best] || (mem[i] == mem[best] && stats[i].ms < stats[best].ms)) { best = static_cast<int>(i); }
    }
    ML_CHECK_VALID_ARGUMENT(best >= 0, "mha_tuned: no attention kernel ran for this node");
    return static_cast<Candidate>(best);
}

class kernel : public WRL::Base<IMLOperatorKernel>
{
public:
    kernel(IMLOperatorKernelCreationContext* context, const Config& cfg, StockFactory stockFactory) : m_cfg(cfg)
    {
        ComPtr<IUnknown> executionObject;
        context->GetExecutionInterface(executionObject.GetAddressOf());
        ComPtr<Dml::IExecutionProvider> provider;
        ORT_THROW_IF_FAILED(executionObject.As(&provider));
        ORT_THROW_IF_FAILED(provider->GetD3DDevice(m_device.GetAddressOf()));

        const LUID luid = m_device->GetAdapterLuid();
        const uint32_t keyGroup = cfg.fp16 ? std::min(mha_chunked::keyGroup(provider.Get()), cfg.seqKv) : cfg.seqKv;
        m_key = Key{luid.LowPart, luid.HighPart, cfg.batch, cfg.numHeads, cfg.headDim, cfg.seqQ, cfg.seqKv, cfg.fp16, cfg.hasBias, keyGroup};
        m_mem = scratchBytes(cfg);

        // a candidate that cannot be built is simply absent
        auto build = [](auto&& make) -> ComPtr<IMLOperatorKernel> {
            try { return make(); } catch (...) { caught("building a kernel"); return nullptr; }
        };
        m_candidates[kChunked] = build([&] { ComPtr<IMLOperatorKernel> k = wil::MakeOrThrow<mha_chunked::kernel>(context, cfg); return k; });
        // DirectML's operator sums over every key in half precision: past kStockMaxKeysHalf its result is off by
        // several percent (mha_chunked.h, keyGroup), so it is left out there unless it is all there is, or the session
        // asked for sums over every key anyway
        if (!cfg.fp16 || cfg.seqKv <= kStockMaxKeysHalf || keyGroup == cfg.seqKv || !m_candidates[kChunked])
        {
            m_candidates[kStock] = build([&] { ComPtr<IMLOperatorKernel> k; stockFactory(context, k.GetAddressOf()); return k; });
        }
        // the shader is one dispatch: past flashWorkLimit() it is not even timed, unless it is all there is
        if (isSupportedHeadDim(cfg.headDim) && (flashWork(cfg) <= flashWorkLimit() || (!m_candidates[kChunked] && !m_candidates[kStock])))
        {
            m_candidates[kFlash] = build([&] { ComPtr<IMLOperatorKernel> k = wil::MakeOrThrow<mha_flash::kernel>(context, cfg); return k; });
        }
    }

    STDMETHOD(Compute)(IMLOperatorKernelContext* context)
    {
        try
        {
            ComPtr<IUnknown> executionObject;
            context->GetExecutionInterface(executionObject.GetAddressOf());
            ComPtr<Dml::IExecutionProvider> provider;
            ORT_THROW_IF_FAILED(executionObject.As(&provider));

            const uint64_t ceiling = memoryCeilingBytes(m_device.Get());
            Stats stats;
            {
                std::lock_guard<std::mutex> lock(statsMutex());
                stats = statsCache()[m_key];
            }

            // time what has no measurement yet, cheapest in memory first; above the ceiling it is not even tried
            // unless nothing else exists
            int lastRun = -1;
            bool anyUnderCeiling = false;
            for (uint32_t i = 0; i < kNumCandidates; i++) { anyUnderCeiling |= m_candidates[i] && m_mem[i] <= ceiling; }
            for (uint32_t i = 0; i < kNumCandidates; i++)
            {
                if (!m_candidates[i] || stats[i].timed || (anyUnderCeiling && m_mem[i] > ceiling)) { continue; }
                double best = std::numeric_limits<double>::infinity();
                for (int rep = 0; rep < 2; rep++)   // the first run of a kernel pays its one-time setup
                {
                    provider->BfxFlushAndWait();
                    const auto t0 = std::chrono::steady_clock::now();
                    if (FAILED(m_candidates[i]->Compute(context))) { best = std::numeric_limits<double>::infinity(); break; }
                    provider->BfxFlushAndWait();
                    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                // a failure is not kept: it may be this moment's (no memory left for the kernel's buffers)
                if (!std::isfinite(best)) { continue; }
                stats[i].timed = true;
                stats[i].ms = best;
                lastRun = static_cast<int>(i);
                std::lock_guard<std::mutex> lock(statsMutex());
                statsCache()[m_key][i] = stats[i];
            }

            // candidates that could not be built never run
            for (uint32_t i = 0; i < kNumCandidates; i++) { if (!m_candidates[i]) { stats[i].timed = false; } }
            const Candidate choice = decide(stats, m_mem, ceiling);
            log(stats, ceiling, choice);

            if (lastRun == static_cast<int>(choice)) { return S_OK; }   // its output is already in place
            // stats: the node as a submission of its own, to time it
            const bool submitStats = Dml::BfxSubmitStats::Enabled();
            if (submitStats) { provider->Flush(); }
            const HRESULT hr = m_candidates[choice]->Compute(context);
            if (submitStats)
            {
                Dml::BfxSubmitStats::g_mhaInList = true;
                provider->Flush();
            }
            return hr;
        }
        catch (...)
        {
            return caught("tuned");
        }
    }

private:
    void log(const Stats& stats, uint64_t ceiling, Candidate choice)
    {
        if (!logEnabled()) { return; }
        {
            std::lock_guard<std::mutex> lock(statsMutex());
            if (logged()[m_key]) { return; }
            logged()[m_key] = true;
        }
        const Config& c = m_cfg;
        fprintf(stderr, "[bfx mha] B%u H%u D%u Sq%u Skv%u %s ceiling %llu MB:", c.batch, c.numHeads, c.headDim, c.seqQ, c.seqKv,
                c.fp16 ? "fp16" : "fp32", static_cast<unsigned long long>(ceiling >> 20));
        for (uint32_t i = 0; i < kNumCandidates; i++)
        {
            if (!m_candidates[i]) { continue; }
            if (stats[i].timed) { fprintf(stderr, " %s %.2f ms / %llu MB;", kCandidateNames[i], stats[i].ms, static_cast<unsigned long long>(m_mem[i] >> 20)); }
            else { fprintf(stderr, " %s not tried / %llu MB;", kCandidateNames[i], static_cast<unsigned long long>(m_mem[i] >> 20)); }
        }
        fprintf(stderr, " -> %s\n", kCandidateNames[choice]);
        fflush(stderr);
    }

    Config m_cfg;
    Key m_key;
    std::array<uint64_t, kNumCandidates> m_mem{};
    ComPtr<ID3D12Device> m_device;
    std::array<ComPtr<IMLOperatorKernel>, kNumCandidates> m_candidates;
};

} // namespace mha_tuned
} // namespace bfx_ops
