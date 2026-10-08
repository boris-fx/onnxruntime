#pragma once

// Which nodes the bfx flash kernel (mha_flash.h) takes over:
// - com.microsoft.MultiHeadAttention in the subset below. GraphPartitioner.cpp includes this to keep
//   those nodes out of fused DML graphs (a fused graph can only hold DML operators, not our shader),
//   and the kernel factory uses the same test on the concrete shapes. Everything else stays with
//   DML_OPERATOR_MULTIHEAD_ATTENTION.
// - bfx.RelPosMultiHeadAttention, SAM's attention with the decomposed relative-position bias. It has
//   no schema: models carry it as a model-local function whose body expands the bias and calls
//   com.microsoft.MultiHeadAttention, so any EP without this kernel (CUDA, CPU) runs the inlined body.
//   ExecutionProvider.cpp declines nodes outside the subset, which then get inlined on DML too.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace bfx_ops {
namespace mha_flash {

enum InputIndex : uint32_t
{
    kQuery = 0,
    kKey = 1,
    kValue = 2,
    kBias = 3,
    kKeyPaddingMask = 4,
    kAttentionBias = 5,
    kPastKey = 6,
    kPastValue = 7,
    kPastSequenceLength = 8,
    kCacheIndirection = 9,
};

// bfx.RelPosMultiHeadAttention(q, k, v, rel_h, rel_w): rel_h (1|B, 1|H, S, Kh), rel_w (1|B, 1|H, S, Kw),
// key j = kh * Kw + kw gets bias rel_h[.., kh] + rel_w[.., kw]. Attributes num_heads, optional scale.
constexpr const char* kRelPosDomain = "bfx";
constexpr const char* kRelPosOpName = "RelPosMultiHeadAttention";
enum RelPosInputIndex : uint32_t
{
    kRelH = 3,
    kRelW = 4,
};

// head sizes with compiled shader variants (GenerateShaders.bat)
constexpr bool isSupportedHeadDim(int64_t d) { return d == 64 || d == 128; }
constexpr uint64_t kChunkedOnlyMinScoreBytes = 256ull << 20;

inline std::string envValue(const char* name)
{
    char* v = nullptr;
    size_t len = 0;
    std::string r;
    if (_dupenv_s(&v, &len, name) == 0 && v) { r = v; }
    free(v);
    return r;
}

// For a catch (...) block: E_FAIL, and with BFX_DML_MHA_LOG=1 what was thrown
inline long caught(const char* where)
{
    static const bool log = [] { const auto s = envValue("BFX_DML_MHA_LOG"); return !s.empty() && s != "0"; }();
    if (log)
    {
        try { throw; }
        catch (const std::exception& e) { fprintf(stderr, "[bfx mha] %s: %s\n", where, e.what()); }
        catch (...) { fprintf(stderr, "[bfx mha] %s: unknown exception\n", where); }
        fflush(stderr);
    }
    return static_cast<long>(0x80004005L);   // E_FAIL
}

// BFX_DML_DISABLE_FLASH_MHA=1 sends every node back to DirectML's own operator (A/B testing);
// RelPosMultiHeadAttention nodes are then inlined into the expanded-bias MHA
inline bool disabledByEnv()
{
    static const bool disabled = [] {
        const auto v = envValue("BFX_DML_DISABLE_FLASH_MHA");
        return !v.empty() && v != "0";
    }();
    return disabled;
}

struct Config
{
    uint32_t batch = 0, seqQ = 0, seqKv = 0, numHeads = 0, headDim = 0;
    bool hasBias = false;           // attention_bias, or rel_h/rel_w
    uint32_t biasDim0 = 1, biasDim1 = 1;
    uint32_t relPosH = 0, relPosW = 0;   // > 0: decomposed rel-pos (Kh, Kw)
    bool fp16 = false;
    float scale = 0;
};

// One node, described independently of where it came from. A dim < 0 is unknown (symbolic).
struct Description
{
    bool relPos = false;                            // bfx.RelPosMultiHeadAttention
    bool isFloat = false, isFloat16 = false;        // element type shared by every tensor
    std::vector<bool> inputValid, outputValid;
    std::vector<int64_t> q, k, v, attentionBias, relH, relW;
    int64_t numHeads = 0;
    int64_t unidirectional = 0;
    std::optional<float> scale;
};

// Returns the config when the kernel handles this node. With unknown dims it answers for the
// shapes it can see; the factory re-checks with the concrete ones.
inline std::optional<Config> match(const Description& n)
{
    if (disabledByEnv()) { return std::nullopt; }
    if (!(n.isFloat || n.isFloat16)) { return std::nullopt; }

    auto valid = [&](const std::vector<bool>& m, uint32_t i) { return i < m.size() && m[i]; };
    auto same = [](int64_t a, int64_t b) { return a < 0 || b < 0 || a == b; };

    // MHA: q, k, v separate; optional attention_bias; nothing else. RelPos: all five inputs.
    if (!valid(n.inputValid, kQuery) || !valid(n.inputValid, kKey) || !valid(n.inputValid, kValue)) { return std::nullopt; }
    for (uint32_t i = 0; i < n.inputValid.size(); i++)
    {
        const bool allowed = i <= kValue || (n.relPos ? (i == kRelH || i == kRelW) : i == kAttentionBias);
        if (n.inputValid[i] && !allowed) { return std::nullopt; }
    }
    if (n.relPos && (!valid(n.inputValid, kRelH) || !valid(n.inputValid, kRelW))) { return std::nullopt; }
    if (!valid(n.outputValid, 0)) { return std::nullopt; }
    for (uint32_t i = 1; i < n.outputValid.size(); i++)
    {
        if (n.outputValid[i]) { return std::nullopt; }
    }
    if (n.unidirectional != 0 || n.numHeads <= 0) { return std::nullopt; }

    // (B, S, H*D) each; k and v share B and Skv; v has the same hidden size as q
    if (n.q.size() != 3 || n.k.size() != 3 || n.v.size() != 3) { return std::nullopt; }
    const int64_t hidden = n.q[2];
    if (hidden < 0 || hidden % n.numHeads != 0) { return std::nullopt; }
    const int64_t headDim = hidden / n.numHeads;
    if (!same(n.k[2], hidden) || !same(n.v[2], hidden)) { return std::nullopt; }
    if (!same(n.q[0], n.k[0]) || !same(n.q[0], n.v[0]) || !same(n.k[1], n.v[1])) { return std::nullopt; }
    if (!isSupportedHeadDim(headDim))
    {
        // no shader for this head size: only the chunked kernel takes it, and only where DirectML's operator would
        // materialize a score matrix of kChunkedOnlyMinScoreBytes or more (a VAE's one head of 384 at 1088p: 2 GB a frame)
        if (n.relPos) { return std::nullopt; }
        if (n.q[0] >= 0 && n.q[1] >= 0 && n.k[1] >= 0 &&
            uint64_t(n.q[0]) * uint64_t(n.numHeads) * uint64_t(n.q[1]) * uint64_t(n.k[1]) * (n.isFloat16 ? 2 : 4) < kChunkedOnlyMinScoreBytes)
        {
            return std::nullopt;
        }
    }

    Config c;
    c.batch = static_cast<uint32_t>(n.q[0] < 0 ? 0 : n.q[0]);
    c.seqQ = static_cast<uint32_t>(n.q[1] < 0 ? 0 : n.q[1]);
    c.seqKv = static_cast<uint32_t>(n.k[1] < 0 ? 0 : n.k[1]);
    c.numHeads = static_cast<uint32_t>(n.numHeads);
    c.headDim = static_cast<uint32_t>(headDim);
    c.fp16 = n.isFloat16;
    c.scale = n.scale.value_or(1.0f / std::sqrt(static_cast<float>(headDim)));

    // (1|B, 1|H, S, last)
    auto biasLead = [&](const std::vector<int64_t>& ab) {
        return ab.size() == 4 && (ab[0] < 0 || ab[0] == 1 || same(ab[0], n.q[0])) &&
               (ab[1] < 0 || ab[1] == 1 || ab[1] == n.numHeads) && same(ab[2], n.q[1]);
    };
    auto dim = [](int64_t d) { return static_cast<uint32_t>(d < 0 ? 0 : d); };

    if (n.relPos)
    {
        // rel_h and rel_w broadcast the same way; Kh * Kw = Skv
        if (!biasLead(n.relH) || !biasLead(n.relW)) { return std::nullopt; }
        if (!same(n.relH[0], n.relW[0]) || !same(n.relH[1], n.relW[1])) { return std::nullopt; }
        if (n.relH[3] >= 0 && n.relW[3] >= 0 && n.k[1] >= 0 && n.relH[3] * n.relW[3] != n.k[1]) { return std::nullopt; }
        c.hasBias = true;
        c.biasDim0 = dim(n.relH[0]);
        c.biasDim1 = dim(n.relH[1]);
        c.relPosH = dim(n.relH[3]);
        c.relPosW = dim(n.relW[3]);
    }
    else if (valid(n.inputValid, kAttentionBias))
    {
        const auto& ab = n.attentionBias;
        if (!biasLead(ab) || !same(ab[3], n.k[1])) { return std::nullopt; }
        c.hasBias = true;
        c.biasDim0 = dim(ab[0]);
        c.biasDim1 = dim(ab[1]);
    }
    return c;
}

// The implementations of a node that match() accepted:
//   Flash   - mha_flash.h, one shader dispatch, no score matrix at all
//   Chunked - mha_chunked.h, DirectML GEMMs over query chunks, scores bounded to one chunk
//   Stock   - DML_OPERATOR_MULTIHEAD_ATTENTION, materializes the whole (B, H, Sq, Skv) score matrix
// Which is best depends on the shape AND the card, so mha_tuned.h measures them per node shape.
enum class Kernel { Stock, Flash, Chunked };

// Set when the choice is not left to mha_tuned.h: rel-pos nodes (the decomposed bias only exists in the
// shader), or BFX_DML_MHA_MODE=flash|chunked|stock for A/B testing; =hybrid is chunked for one-head nodes, else flash.
inline std::optional<Kernel> forcedKernel(const Config& c)
{
    if (c.relPosW) { return Kernel::Flash; }
    static const std::string mode = envValue("BFX_DML_MHA_MODE");
    const bool shader = isSupportedHeadDim(c.headDim);
    if (mode == "flash") { return shader ? Kernel::Flash : Kernel::Chunked; }
    if (mode == "chunked") { return Kernel::Chunked; }
    if (mode == "stock") { return Kernel::Stock; }
    if (mode == "hybrid") { return c.numHeads == 1 || !shader ? Kernel::Chunked : Kernel::Flash; }
    return std::nullopt;
}

template <typename NodeT>
bool isRelPosNode(const NodeT& node)
{
    return node.OpType() == kRelPosOpName && node.Domain() == kRelPosDomain;
}

// Graph-level test used by the partitioner and the EP. NodeT is onnxruntime::Node; a template so
// this header does not pull in the graph headers itself.
template <typename NodeT>
bool nodeIsCandidate(const NodeT& node)
{
    Description d;
    d.relPos = isRelPosNode(node);
    if (!d.relPos && (node.OpType() != "MultiHeadAttention" || node.Domain() != "com.microsoft")) { return false; }

    const auto& inputs = node.InputDefs();
    for (size_t i = 0; i < inputs.size(); i++) { d.inputValid.push_back(inputs[i] && inputs[i]->Exists()); }
    const auto& outputs = node.OutputDefs();
    for (size_t i = 0; i < outputs.size(); i++) { d.outputValid.push_back(outputs[i] && outputs[i]->Exists()); }

    auto dims = [&](uint32_t i) {
        std::vector<int64_t> r;
        if (i >= inputs.size() || !d.inputValid[i] || !inputs[i]->Shape()) { return r; }
        for (const auto& dim : inputs[i]->Shape()->dim()) { r.push_back(dim.has_dim_value() ? dim.dim_value() : -1); }
        return r;
    };
    d.q = dims(kQuery);
    d.k = dims(kKey);
    d.v = dims(kValue);
    if (d.relPos)
    {
        d.relH = dims(kRelH);
        d.relW = dims(kRelW);
    }
    else
    {
        d.attentionBias = dims(kAttentionBias);
    }

    const auto* type = inputs[kQuery]->TypeAsProto();
    if (type && type->has_tensor_type())
    {
        d.isFloat = type->tensor_type().elem_type() == 1;     // TensorProto_DataType_FLOAT
        d.isFloat16 = type->tensor_type().elem_type() == 10;  // TensorProto_DataType_FLOAT16
    }

    const auto& attrs = node.GetAttributes();
    if (auto it = attrs.find("num_heads"); it != attrs.end()) { d.numHeads = it->second.i(); }
    if (auto it = attrs.find("unidirectional"); it != attrs.end()) { d.unidirectional = it->second.i(); }
    if (auto it = attrs.find("scale"); it != attrs.end()) { d.scale = it->second.f(); }

    const auto cfg = match(d);
    // forced to the stock operator, it may as well stay in a fused DML graph
    return cfg && forcedKernel(*cfg) != Kernel::Stock;
}

} // namespace mha_flash
} // namespace bfx_ops
