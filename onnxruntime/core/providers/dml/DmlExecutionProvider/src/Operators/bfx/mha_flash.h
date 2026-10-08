#pragma once

#include "../../../../OperatorAuthorHelper/OperatorHelper.h"
#include "../../MLOperatorAuthorImpl.h"

#include "../../External/D3DX12/d3dx12.h"
#include <d3d12.h>

#include <wrl/client.h>
#include <wrl/implements.h>

#include "bfx_ops.h"
#include "d3d_util.h"
#include "roto_common.h"
#include "mha_flash_match.h"

using namespace Microsoft::WRL;

namespace bfx_ops {
namespace mha_flash {

#include "mha_flash_shader_constants.h"

// The shader headers are produced using "GenerateShaders.bat"
namespace main_d64_fp32 {
    #include "GeneratedShaders/mha_flash_d64_fp32.h"
}
namespace main_d64_fp16 {
    #include "GeneratedShaders/mha_flash_d64_fp16.h"
}
namespace combine_d64_fp32 {
    #include "GeneratedShaders/mha_flash_combine_d64_fp32.h"
}
namespace combine_d64_fp16 {
    #include "GeneratedShaders/mha_flash_combine_d64_fp16.h"
}
namespace main_d128_fp32 {
    #include "GeneratedShaders/mha_flash_d128_fp32.h"
}
namespace main_d128_fp16 {
    #include "GeneratedShaders/mha_flash_d128_fp16.h"
}
namespace combine_d128_fp32 {
    #include "GeneratedShaders/mha_flash_combine_d128_fp32.h"
}
namespace combine_d128_fp16 {
    #include "GeneratedShaders/mha_flash_combine_d128_fp16.h"
}

// must match mha_flash.hlsl
constexpr uint32_t kBlockQ = 64;
constexpr uint32_t kBlockK = 32;
constexpr uint32_t kNumBindings = 7;

// Split-K aims for at least this many thread groups in the main pass. Overridable for tuning.
inline uint32_t targetGroups()
{
    static const uint32_t v = [] {
        const auto s = envValue("BFX_DML_FLASH_MHA_TARGET_GROUPS");
        return s.empty() ? 512u : static_cast<uint32_t>(std::max(1, std::atoi(s.c_str())));
    }();
    return v;
}

inline std::optional<Config> match(const MLOperatorKernelCreationContext& ctx, bool relPos)
{
    Description d;
    d.relPos = relPos;
    for (uint32_t i = 0; i < ctx.GetInputCount(); i++) { d.inputValid.push_back(ctx.IsInputValid(i)); }
    for (uint32_t i = 0; i < ctx.GetOutputCount(); i++) { d.outputValid.push_back(ctx.IsOutputValid(i)); }
    if (!ctx.IsInputValid(kQuery)) { return std::nullopt; }

    auto dims = [&](uint32_t i) {
        std::vector<int64_t> r;
        if (i < ctx.GetInputCount() && ctx.IsInputValid(i))
        {
            for (auto x : ctx.GetInputTensorShape(i)) { r.push_back(x); }
        }
        return r;
    };
    d.q = dims(kQuery);
    d.k = dims(kKey);
    d.v = dims(kValue);
    if (relPos)
    {
        d.relH = dims(kRelH);
        d.relW = dims(kRelW);
    }
    else
    {
        d.attentionBias = dims(kAttentionBias);
    }

    const auto dt = ctx.GetInputEdgeDescription(kQuery).tensorDataType;
    d.isFloat = dt == MLOperatorTensorDataType::Float;
    d.isFloat16 = dt == MLOperatorTensorDataType::Float16;

    d.numHeads = ctx.GetAttribute<int64_t>("num_heads");
    if (!relPos) { d.unidirectional = ctx.GetOptionalAttribute<int64_t>("unidirectional", 0); }
    if (ctx.HasAttribute("scale", MLOperatorAttributeType::Float)) { d.scale = ctx.GetAttribute<float>("scale"); }

    auto c = match(d);
    // the factory needs every dim
    if (c && (c->batch == 0 || c->seqQ == 0 || c->seqKv == 0 || (c->hasBias && (c->biasDim0 == 0 || c->biasDim1 == 0))))
    {
        return std::nullopt;
    }
    return c;
}

// com.microsoft.MultiHeadAttention for the subset in mha_flash_match.h, as one flash attention
// dispatch (plus a small combine dispatch when the keys are split). Built per shape by the EP, like
// every DML kernel here; the PSOs come from roto::cachedShader so rebuilding is cheap.
class kernel : public WRL::Base<IMLOperatorKernel>
{
public:
    // Registered as an internal operator (the MultiHeadAttention registration), so the execution
    // interface is the DML execution provider rather than a command list, and tensors arrive in UAV state.
    kernel(IMLOperatorKernelCreationContext* context, const Config& cfg) : m_cfg(cfg)
    {
        ComPtr<IUnknown> executionObject;
        context->GetExecutionInterface(executionObject.GetAddressOf());
        ComPtr<Dml::IExecutionProvider> provider;
        ORT_THROW_IF_FAILED(executionObject.As(&provider));
        ComPtr<ID3D12Device> device;
        ORT_THROW_IF_FAILED(provider->GetD3DDevice(device.GetAddressOf()));

        ML_CHECK_VALID_ARGUMENT(isSupportedHeadDim(cfg.headDim), "mha_flash: no shader variant for this head size");
        auto shader = [](const BYTE* code, size_t size) { return ComputeShaderConfig{code, size, kNumBindings, num_els_constants}; };
        const bool d128 = cfg.headDim == 128;
        const ComputeShaderConfig mainCfg = cfg.fp16
            ? (d128 ? shader(main_d128_fp16::g_mha_flash, sizeof(main_d128_fp16::g_mha_flash)) : shader(main_d64_fp16::g_mha_flash, sizeof(main_d64_fp16::g_mha_flash)))
            : (d128 ? shader(main_d128_fp32::g_mha_flash, sizeof(main_d128_fp32::g_mha_flash)) : shader(main_d64_fp32::g_mha_flash, sizeof(main_d64_fp32::g_mha_flash)));
        const ComputeShaderConfig combineCfg = cfg.fp16
            ? (d128 ? shader(combine_d128_fp16::g_mha_flash_combine, sizeof(combine_d128_fp16::g_mha_flash_combine)) : shader(combine_d64_fp16::g_mha_flash_combine, sizeof(combine_d64_fp16::g_mha_flash_combine)))
            : (d128 ? shader(combine_d128_fp32::g_mha_flash_combine, sizeof(combine_d128_fp32::g_mha_flash_combine)) : shader(combine_d64_fp32::g_mha_flash_combine, sizeof(combine_d64_fp32::g_mha_flash_combine)));
        m_main = roto::cachedShader(device, mainCfg);
        m_combine = roto::cachedShader(device, combineCfg);
    }

    STDMETHOD(Compute)(IMLOperatorKernelContext* context)
    {
        try
        {
            ComPtr<IUnknown> executionObject;
            context->GetExecutionInterface(executionObject.GetAddressOf());
            ComPtr<Dml::IExecutionProvider> provider;
            ORT_THROW_IF_FAILED(executionObject.As(&provider));

            // internal operators see allocation handles, not resources
            auto decode = [&](IUnknown* allocation) {
                ComPtr<ID3D12Resource> r = provider->DecodeResource(allocation);
                ML_CHECK_VALID_ARGUMENT(r != nullptr, "mha_flash: could not decode a tensor allocation");
                return r;
            };
            auto resource = [&](IMLOperatorTensor* t) {
                ComPtr<IUnknown> u;
                t->GetDataInterface(u.GetAddressOf());
                return decode(u.Get());
            };
            auto input = [&](uint32_t i) {
                ComPtr<IMLOperatorTensor> t;
                ORT_THROW_IF_FAILED(context->GetInputTensor(i, t.GetAddressOf()));
                ML_CHECK_VALID_ARGUMENT(t && !t->IsCpuData(), "mha_flash: expected a GPU input");
                return resource(t.Get());
            };
            auto temp = [&](size_t bytes) {
                ComPtr<IUnknown> u;
                ORT_THROW_IF_FAILED(context->AllocateTemporaryData(std::max<size_t>(bytes, 4), u.GetAddressOf()));
                return decode(u.Get());
            };

            ComPtr<IMLOperatorTensor> outTensor;
            ORT_THROW_IF_FAILED(context->GetOutputTensor(0, outTensor.GetAddressOf()));
            auto out = resource(outTensor.Get());
            auto q = input(kQuery);
            auto k = input(kKey);
            auto v = input(kValue);
            // unused slots get their own scratch buffer: one resource must not appear twice in a barrier batch
            const bool relPos = m_cfg.relPosW > 0;
            auto bias = relPos ? input(kRelH) : m_cfg.hasBias ? input(kAttentionBias) : temp(4);
            auto relW = relPos ? input(kRelW) : temp(4);

            const Config& c = m_cfg;
            const uint32_t numQBlocks = roto::gridFor(c.seqQ, kBlockQ);
            const uint32_t groups = numQBlocks * c.numHeads * c.batch;
            const uint32_t maxSplits = roto::gridFor(c.seqKv, kBlockK);
            uint32_t splits = 1;
            if (groups < targetGroups())
            {
                splits = std::min(roto::gridFor(targetGroups(), groups), maxSplits);
            }
            const uint32_t keysPerSplit = roto::gridFor(roto::gridFor(c.seqKv, splits), kBlockK) * kBlockK;
            splits = roto::gridFor(c.seqKv, keysPerSplit);

            const uint64_t rows = uint64_t(c.batch) * c.numHeads * c.seqQ;
            const uint64_t partOFloats = splits > 1 ? uint64_t(splits) * rows * c.headDim : 0;
            const uint64_t partFloats = splits > 1 ? partOFloats + uint64_t(splits) * rows * 2 : 1;
            auto part = temp(static_cast<size_t>(partFloats * sizeof(float)));

            const uint64_t combineThreads = rows * (c.headDim / 4);
            const uint32_t combineGroups = static_cast<uint32_t>((combineThreads + 63) / 64);
            const uint32_t combineX = std::min(combineGroups, roto::kMaxThreadGroupsPerDimension);
            const uint32_t combineY = roto::gridFor(combineGroups, combineX);

            shader_constants sc = {};
            sc.batch = c.batch;
            sc.seq_q = c.seqQ;
            sc.seq_kv = c.seqKv;
            sc.num_heads = c.numHeads;
            sc.q_row_stride = c.numHeads * c.headDim;
            sc.k_row_stride = c.numHeads * c.headDim;
            sc.v_row_stride = c.numHeads * c.headDim;
            sc.q_scale = c.scale * 1.4426950408889634f;
            sc.has_bias = c.hasBias ? 1 : 0;
            sc.bias_dim0 = c.biasDim0;
            sc.bias_dim1 = c.biasDim1;
            sc.num_splits = splits;
            sc.keys_per_split = keysPerSplit;
            sc.num_q_blocks = numQBlocks;
            sc.part_ml_offset = static_cast<uint32_t>(partOFloats);
            sc.combine_groups_x = combineX;
            sc.rel_pos_h = c.relPosH;
            sc.rel_pos_w = c.relPosW;

            ComPtr<ID3D12GraphicsCommandList> commandList;
            ORT_THROW_IF_FAILED(provider->GetCommandListForRecording(commandList.GetAddressOf()));

            const uint32_t gridX = numQBlocks * splits;
            roto::checkDispatchGrid(gridX, c.numHeads, "mha_flash");
            roto::checkDispatchGrid(c.batch, combineY, "mha_flash");
            m_main->run(commandList, {gridX, c.numHeads, c.batch}, {q, k, v, bias, out, part, relW}, &sc, false);
            if (splits > 1)
            {
                m_combine->run(commandList, {combineX, combineY}, {q, k, v, bias, out, part, relW}, &sc, false);
            }
        }
        catch (...)
        {
            return E_FAIL;
        }
        return S_OK;
    }

private:
    Config m_cfg;
    std::shared_ptr<ComputeShader> m_main;
    std::shared_ptr<ComputeShader> m_combine;
};

// bfx.RelPosMultiHeadAttention. The EP only claims nodes nodeIsCandidate accepts (the rest are inlined),
// so a failed match here means concrete shapes the graph shapes did not reveal.
struct rel_pos_factory : public WRL::Base<IMLOperatorKernelFactory>
{
    STDMETHOD(CreateKernel)(IMLOperatorKernelCreationContext* context, IMLOperatorKernel** kernel)
    {
        try
        {
            auto cfg = match(MLOperatorKernelCreationContext(context), true);
            ML_CHECK_VALID_ARGUMENT(cfg.has_value(), "RelPosMultiHeadAttention: shapes outside the flash kernel's subset");
            auto k = wil::MakeOrThrow<mha_flash::kernel>(context, *cfg);
            k.CopyTo(kernel);
            return S_OK;
        }
        catch (...)
        {
            return E_FAIL;
        }
    }
};

// output = query's shape
struct rel_pos_shapes : public WRL::Base<IMLOperatorShapeInferrer>
{
    STDMETHOD(InferOutputShapes)(IMLOperatorShapeInferenceContext* context) noexcept
    {
        try
        {
            MLShapeInferenceContext ctx(context);
            const auto q = ctx.GetInputTensorShape(kQuery);
            ORT_THROW_IF_FAILED(context->SetOutputTensorShape(0, static_cast<uint32_t>(q.size()), q.data()));
        }
        catch (...)
        {
            return E_FAIL;
        }
        return S_OK;
    }
};

// Internal like MultiHeadAttention, so the kernel sees the EP (allocation handles, UAV-state tensors).
inline void registerRelPos(IMLOperatorRegistry* registry)
{
    MLOperatorKernelDescription desc = {};
    desc.domain = kRelPosDomain;
    desc.name = kRelPosOpName;
    desc.minimumOperatorSetVersion = 1;
    desc.executionType = MLOperatorExecutionType::D3D12;
    desc.options = MLOperatorKernelOptions::None;

    auto factory = wil::MakeOrThrow<rel_pos_factory>();
    auto shapes = wil::MakeOrThrow<rel_pos_shapes>();
    ComPtr<IMLOperatorRegistryPrivate> registryPrivate;
    ORT_THROW_IF_FAILED(registry->QueryInterface(IID_PPV_ARGS(&registryPrivate)));
    ORT_THROW_IF_FAILED(registryPrivate->RegisterOperatorKernel(&desc, factory.Get(), shapes.Get(), nullptr,
                                                                true,    // isInternalOperator
                                                                false)); // supportsGraph
}

} // namespace mha_flash
} // namespace bfx_ops
