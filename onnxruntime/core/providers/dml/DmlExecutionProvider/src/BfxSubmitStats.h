// BFX: GPU submissions. Windows resets the device when one submission (ExecuteCommandLists) runs past TdrDelay (2 s
// by default), however short its operators are, so the recorder submits every MaxOpsPerSubmission() operators
// instead of once per run. Opt-in statistics (BFX_DML_SUBMIT_STATS=1): every submission waited for and timed.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace Dml::BfxSubmitStats
{
    inline bool Enabled()
    {
        static const bool enabled = []
        {
            size_t len = 0;
            char* v = nullptr;
            const bool on = _dupenv_s(&v, &len, "BFX_DML_SUBMIT_STATS") == 0 && v != nullptr && len > 1 && v[0] != '0';
            free(v);
            return on;
        }();
        return enabled;
    }

    // BFX_DML_SUBMIT_MAX_OPS, default 16; 0 = only when the run needs it (upstream)
    inline uint32_t MaxOpsPerSubmission()
    {
        static const uint32_t v = []
        {
            size_t len = 0;
            char* s = nullptr;
            uint32_t r = 16;
            if (_dupenv_s(&s, &len, "BFX_DML_SUBMIT_MAX_OPS") == 0 && s != nullptr && len > 1) { r = static_cast<uint32_t>(std::max(0, atoi(s))); }
            free(s);
            return r;
        }();
        return v;
    }

    struct Run
    {
        uint64_t submissions = 0, ops = 0, maxOps = 0, prebuiltLists = 0, over500ms = 0;
        double totalMs = 0, maxMs = 0;
        uint64_t maxMsOps = 0, maxMsPrebuilt = 0;
        uint64_t mhaSubmissions = 0;
        double mhaMaxMs = 0, mhaTotalMs = 0;
    };
    inline Run g_run;
    inline uint64_t g_opsInList = 0;        // operators recorded into the open command list
    inline std::string g_lastNode;          // the kernels that ran since the last submission (stats only)
    inline void KernelRan(const std::string& name)
    {
        if (g_lastNode.size() < 600) { g_lastNode += (g_lastNode.empty() ? "" : ", ") + name; }
    }
    inline bool g_mhaInList = false;        // the open list holds a flash attention node (submitted on its own)

    inline void OpRecorded() { ++g_opsInList; }

    // one ExecuteCommandLists: `ops` recorded operators + `prebuilt` fused-graph command lists, `ms` on the GPU
    inline void Submitted(uint64_t ops, uint64_t prebuilt, double ms)
    {
        auto& r = g_run;
        ++r.submissions;
        r.ops += ops;
        r.prebuiltLists += prebuilt;
        r.totalMs += ms;
        if (ops > r.maxOps) r.maxOps = ops;
        if (ms > 500) ++r.over500ms;
        if (ms > 1000)
        {
            printf("[bfx] slow submission %.1f ms: %llu ops + %llu fused lists, kernels %s\n", ms, (unsigned long long)ops,
                   (unsigned long long)prebuilt, g_lastNode.c_str());
            fflush(stdout);
        }
        if (ms > r.maxMs) { r.maxMs = ms; r.maxMsOps = ops; r.maxMsPrebuilt = prebuilt; }
        g_lastNode.clear();
        if (g_mhaInList)
        {
            ++r.mhaSubmissions;
            r.mhaTotalMs += ms;
            if (ms > r.mhaMaxMs) r.mhaMaxMs = ms;
            g_mhaInList = false;
        }
    }

    inline void PrintAndReset()
    {
        const auto& r = g_run;
        if (r.submissions)
        {
            printf("[bfx] submissions: %llu (%llu ops recorded, %llu fused-graph lists), GPU %.1f ms; longest %.1f ms (%llu ops + %llu fused lists); most ops in one %llu; over 500 ms: %llu\n",
                   (unsigned long long)r.submissions, (unsigned long long)r.ops, (unsigned long long)r.prebuiltLists, r.totalMs, r.maxMs,
                   (unsigned long long)r.maxMsOps, (unsigned long long)r.maxMsPrebuilt, (unsigned long long)r.maxOps, (unsigned long long)r.over500ms);
            if (r.mhaSubmissions)
                printf("[bfx]   attention nodes: %llu, GPU %.1f ms, longest %.1f ms\n", (unsigned long long)r.mhaSubmissions, r.mhaTotalMs, r.mhaMaxMs);
            fflush(stdout);
        }
        g_run = Run{};
    }
}
