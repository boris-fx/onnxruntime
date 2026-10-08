#pragma once

// com.microsoft.MultiHeadAttention for the subset in mha_flash_match.h, as DirectML GEMM / softmax /
// GEMM over chunks of queries, all reusing one pair of chunk-sized buffers.
//
// Why not just DML_OPERATOR_MULTIHEAD_ATTENTION: for head sizes outside its own flash shaders it
// materializes the whole (B, H, S, Skv) score matrix, and inside a fused DML graph the intermediates of
// independent branches are never aliased, so a model with many attention nodes holds all of them at once.
// Why not only the flash shader (mha_flash.h): HLSL cannot reach the tensor cores that DirectML's GEMM
// metacommands use, so it is slower. This keeps DirectML's GEMMs and bounds the scores to one chunk.
//
// Per chunk of queries [r0, r0 + n):
//   P0 = scale * Q[r0:r0+n] K^T + attention_bias[..., r0:r0+n, :]   (GEMM, bias as C, broadcast by stride 0)
//   P1 = softmax(P0, last axis)
//   out[r0:r0+n] = P1 V                                               (GEMM, written through strides)
// Q, K, V and the output stay (B, S, H*D) in memory; the (B, H, rows, D) views are strided tensor descs.

#include "mha_flash_match.h"

namespace bfx_ops {
namespace mha_chunked {

using namespace mha_flash;

// bytes allowed for each of the two score buffers (P0, P1)
inline size_t chunkBudgetBytes()
{
    static const size_t v = [] {
        const auto s = envValue("BFX_DML_MHA_CHUNK_MB");
        // 32: at S=11264 x 12 heads, 8 MB chunks are 364 GEMM rounds and 2.7x slower than 32 MB's 91
        const int mb = s.empty() ? 32 : std::max(1, std::atoi(s.c_str()));
        return static_cast<size_t>(mb) << 20;
    }();
    return v;
}

// DML_BUFFER_TENSOR_DESC with its sizes/strides owned alongside
struct TensorView
{
    std::array<uint32_t, 4> sizes{};
    std::array<uint32_t, 4> strides{};
    DML_BUFFER_TENSOR_DESC buffer{};
    DML_TENSOR_DESC desc{};

    TensorView(DML_TENSOR_DATA_TYPE type, std::array<uint32_t, 4> s, std::array<uint32_t, 4> st, uint32_t elementBytes)
        : sizes(s), strides(st)
    {
        uint64_t lastIndex = 0;
        for (int i = 0; i < 4; i++) { lastIndex += uint64_t(sizes[i] - 1) * strides[i]; }
        buffer.DataType = type;
        buffer.Flags = DML_TENSOR_FLAG_NONE;
        buffer.DimensionCount = 4;
        buffer.Sizes = sizes.data();
        buffer.Strides = strides.data();
        buffer.TotalTensorSizeInBytes = ((lastIndex + 1) * elementBytes + 3) & ~3ull;
        buffer.GuaranteedBaseOffsetAlignment = 0;
        desc = DML_TENSOR_DESC{DML_TENSOR_TYPE_BUFFER, &buffer};
    }
    TensorView(const TensorView&) = delete;
    TensorView& operator=(const TensorView&) = delete;
};

inline std::array<uint32_t, 4> packedStrides(std::array<uint32_t, 4> s)
{
    return {s[1] * s[2] * s[3], s[2] * s[3], s[3], 1};
}

// One compiled DML operator plus its persistent resource
struct CompiledOp
{
    ComPtr<IDMLCompiledOperator> op;
    ComPtr<ID3D12Resource> persistent;
    ComPtr<IUnknown> persistentPooling;
    std::optional<DML_BUFFER_BINDING> persistentBinding;

    void compile(Dml::IExecutionProvider* provider, IDMLDevice* device, const DML_OPERATOR_DESC& desc,
                 DML_EXECUTION_FLAGS flags, uint32_t numInputs)
    {
        ComPtr<IDMLOperator> dmlOp;
        ORT_THROW_IF_FAILED(device->CreateOperator(&desc, IID_PPV_ARGS(&dmlOp)));
        ORT_THROW_IF_FAILED(device->CompileOperator(dmlOp.Get(), flags, IID_PPV_ARGS(&op)));
        const UINT64 persistentBytes = op->GetBindingProperties().PersistentResourceSize;
        if (persistentBytes > 0)
        {
            ORT_THROW_IF_FAILED(provider->AllocatePooledResource(static_cast<size_t>(persistentBytes), ::AllocatorRoundingMode::Enabled,
                                                                 persistent.GetAddressOf(), persistentPooling.GetAddressOf()));
            persistentBinding = DML_BUFFER_BINDING{persistent.Get(), 0, persistentBytes};
        }
        std::vector<DML_BUFFER_BINDING> initInputs(numInputs);
        ORT_THROW_IF_FAILED(provider->InitializeOperator(op.Get(), persistentBinding ? &*persistentBinding : nullptr,
                                                         gsl::make_span(initInputs)));
    }
};

class kernel : public WRL::Base<IMLOperatorKernel>
{
public:
    // Internal operator: the execution interface is the DML execution provider (see mha_flash.h).
    kernel(IMLOperatorKernelCreationContext* context, const Config& cfg) : m_cfg(cfg)
    {
        ComPtr<IUnknown> executionObject;
        context->GetExecutionInterface(executionObject.GetAddressOf());
        ORT_THROW_IF_FAILED(executionObject.As(&m_provider));
        ComPtr<IDMLDevice> device;
        ORT_THROW_IF_FAILED(m_provider->GetDmlDevice(device.GetAddressOf()));

        const uint32_t elementBytes = cfg.fp16 ? 2 : 4;
        const uint64_t rowBytes = uint64_t(cfg.batch) * cfg.numHeads * cfg.seqKv * elementBytes;
        uint32_t rows = static_cast<uint32_t>(std::max<uint64_t>(1, chunkBudgetBytes() / rowBytes));
        if (rows < cfg.seqQ)
        {
            // chunk offsets into the bias must stay 16-byte aligned (DML_MINIMUM_BUFFER_TENSOR_ALIGNMENT)
            rows = std::max<uint32_t>(8, rows & ~7u);
        }
        m_chunkRows = std::min(rows, cfg.seqQ);
        m_numChunks = roto::gridFor(cfg.seqQ, m_chunkRows);
        m_tailRows = cfg.seqQ - (m_numChunks - 1) * m_chunkRows;

        DML_EXECUTION_FLAGS flags = cfg.fp16 ? DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION : DML_EXECUTION_FLAG_NONE;
        if (!m_provider->MetacommandsEnabled()) { flags |= DML_EXECUTION_FLAG_DISABLE_META_COMMANDS; }

        m_full = compileSet(device.Get(), flags, m_chunkRows);
        if (m_tailRows != m_chunkRows) { m_tail = compileSet(device.Get(), flags, m_tailRows); }
    }

    STDMETHOD(Compute)(IMLOperatorKernelContext* context)
    {
        try
        {
            auto decode = [&](IUnknown* allocation) {
                ComPtr<ID3D12Resource> r = m_provider->DecodeResource(allocation);
                ML_CHECK_VALID_ARGUMENT(r != nullptr, "mha_chunked: could not decode a tensor allocation");
                return r;
            };
            auto input = [&](uint32_t i) {
                ComPtr<IMLOperatorTensor> t;
                ORT_THROW_IF_FAILED(context->GetInputTensor(i, t.GetAddressOf()));
                ComPtr<IUnknown> u;
                t->GetDataInterface(u.GetAddressOf());
                return decode(u.Get());
            };
            auto temp = [&](size_t bytes) {
                ComPtr<IUnknown> u;
                ORT_THROW_IF_FAILED(context->AllocateTemporaryData(std::max<size_t>(bytes, 4), u.GetAddressOf()));
                return decode(u.Get());
            };

            const Config& c = m_cfg;
            const uint64_t elementBytes = c.fp16 ? 2 : 4;
            ComPtr<IMLOperatorTensor> outTensor;
            ORT_THROW_IF_FAILED(context->GetOutputTensor(0, outTensor.GetAddressOf()));
            ComPtr<IUnknown> outUnk;
            outTensor->GetDataInterface(outUnk.GetAddressOf());
            auto out = decode(outUnk.Get());
            auto q = input(kQuery);
            auto k = input(kKey);
            auto v = input(kValue);
            ComPtr<ID3D12Resource> bias = c.hasBias ? input(kAttentionBias) : nullptr;

            const uint64_t scoreBytes = uint64_t(c.batch) * c.numHeads * m_chunkRows * c.seqKv * elementBytes;
            auto p0 = temp(static_cast<size_t>(scoreBytes));
            auto p1 = temp(static_cast<size_t>(scoreBytes));

            auto whole = [](ID3D12Resource* r, uint64_t offset) {
                return DML_BUFFER_BINDING{r, offset, r->GetDesc().Width - offset};
            };
            auto execute = [&](CompiledOp& op, std::vector<DML_BUFFER_BINDING>& ins, std::vector<DML_BUFFER_BINDING>& outs) {
                std::vector<DML_BINDING_DESC> inDescs(ins.size());
                for (size_t i = 0; i < ins.size(); i++)
                {
                    inDescs[i] = ins[i].Buffer ? DML_BINDING_DESC{DML_BINDING_TYPE_BUFFER, &ins[i]} : DML_BINDING_DESC{DML_BINDING_TYPE_NONE, nullptr};
                }
                std::vector<DML_BINDING_DESC> outDescs(outs.size());
                for (size_t i = 0; i < outs.size(); i++) { outDescs[i] = DML_BINDING_DESC{DML_BINDING_TYPE_BUFFER, &outs[i]}; }
                ORT_THROW_IF_FAILED(m_provider->ExecuteOperator(op.op.Get(), op.persistentBinding ? &*op.persistentBinding : nullptr,
                                                                gsl::make_span(inDescs), gsl::make_span(outDescs)));
            };

            const uint64_t hidden = uint64_t(c.numHeads) * c.headDim;
            for (uint32_t chunk = 0; chunk < m_numChunks; chunk++)
            {
                const uint64_t r0 = uint64_t(chunk) * m_chunkRows;
                OpSet& ops = (chunk == m_numChunks - 1 && m_tail) ? *m_tail : *m_full;

                std::vector<DML_BUFFER_BINDING> gemm1In = {
                    whole(q.Get(), r0 * hidden * elementBytes),
                    whole(k.Get(), 0),
                    c.hasBias ? whole(bias.Get(), r0 * c.seqKv * elementBytes) : DML_BUFFER_BINDING{},
                };
                std::vector<DML_BUFFER_BINDING> gemm1Out = {whole(p0.Get(), 0)};
                execute(ops.gemm1, gemm1In, gemm1Out);

                std::vector<DML_BUFFER_BINDING> softmaxIn = {whole(p0.Get(), 0)};
                std::vector<DML_BUFFER_BINDING> softmaxOut = {whole(p1.Get(), 0)};
                execute(ops.softmax, softmaxIn, softmaxOut);

                std::vector<DML_BUFFER_BINDING> gemm2In = {whole(p1.Get(), 0), whole(v.Get(), 0), DML_BUFFER_BINDING{}};
                std::vector<DML_BUFFER_BINDING> gemm2Out = {whole(out.Get(), r0 * hidden * elementBytes)};
                execute(ops.gemm2, gemm2In, gemm2Out);
            }
        }
        catch (...)
        {
            return E_FAIL;
        }
        return S_OK;
    }

private:
    struct OpSet
    {
        CompiledOp gemm1, softmax, gemm2;
    };

    std::unique_ptr<OpSet> compileSet(IDMLDevice* device, DML_EXECUTION_FLAGS flags, uint32_t rows)
    {
        const Config& c = m_cfg;
        const auto type = c.fp16 ? DML_TENSOR_DATA_TYPE_FLOAT16 : DML_TENSOR_DATA_TYPE_FLOAT32;
        const uint32_t eb = c.fp16 ? 2 : 4;
        const uint32_t B = c.batch, H = c.numHeads, S = c.seqQ, Skv = c.seqKv, D = c.headDim;

        // (B, S, H*D) in memory, viewed as (B, H, tokens, D)
        TensorView qView(type, {B, H, rows, D}, {S * H * D, D, H * D, 1}, eb);
        TensorView kView(type, {B, H, Skv, D}, {Skv * H * D, D, H * D, 1}, eb);
        TensorView vView(type, {B, H, Skv, D}, {Skv * H * D, D, H * D, 1}, eb);
        TensorView outView(type, {B, H, rows, D}, {S * H * D, D, H * D, 1}, eb);
        TensorView scores(type, {B, H, rows, Skv}, packedStrides({B, H, rows, Skv}), eb);
        TensorView probs(type, {B, H, rows, Skv}, packedStrides({B, H, rows, Skv}), eb);
        // attention_bias (1|B, 1|H, S, Skv): broadcast dims get stride 0
        TensorView biasView(type, {B, H, rows, Skv},
                            {c.biasDim0 == 1 ? 0 : c.biasDim1 * S * Skv, c.biasDim1 == 1 ? 0 : S * Skv, Skv, 1}, eb);

        auto set = std::make_unique<OpSet>();

        DML_GEMM_OPERATOR_DESC gemm1 = {};
        gemm1.ATensor = &qView.desc;
        gemm1.BTensor = &kView.desc;
        gemm1.CTensor = c.hasBias ? &biasView.desc : nullptr;
        gemm1.OutputTensor = &scores.desc;
        gemm1.TransA = DML_MATRIX_TRANSFORM_NONE;
        gemm1.TransB = DML_MATRIX_TRANSFORM_TRANSPOSE;
        gemm1.Alpha = c.scale;
        gemm1.Beta = c.hasBias ? 1.0f : 0.0f;
        set->gemm1.compile(m_provider.Get(), device, DML_OPERATOR_DESC{DML_OPERATOR_GEMM, &gemm1}, flags, 3);

        const UINT axis = 3;
        DML_ACTIVATION_SOFTMAX1_OPERATOR_DESC softmax = {};
        softmax.InputTensor = &scores.desc;
        softmax.OutputTensor = &probs.desc;
        softmax.AxisCount = 1;
        softmax.Axes = &axis;
        set->softmax.compile(m_provider.Get(), device, DML_OPERATOR_DESC{DML_OPERATOR_ACTIVATION_SOFTMAX1, &softmax}, flags, 1);

        DML_GEMM_OPERATOR_DESC gemm2 = {};
        gemm2.ATensor = &probs.desc;
        gemm2.BTensor = &vView.desc;
        gemm2.CTensor = nullptr;
        gemm2.OutputTensor = &outView.desc;
        gemm2.TransA = DML_MATRIX_TRANSFORM_NONE;
        gemm2.TransB = DML_MATRIX_TRANSFORM_NONE;
        gemm2.Alpha = 1.0f;
        gemm2.Beta = 0.0f;
        set->gemm2.compile(m_provider.Get(), device, DML_OPERATOR_DESC{DML_OPERATOR_GEMM, &gemm2}, flags, 3);

        return set;
    }

    Config m_cfg;
    ComPtr<Dml::IExecutionProvider> m_provider;
    uint32_t m_chunkRows = 0, m_numChunks = 0, m_tailRows = 0;
    std::unique_ptr<OpSet> m_full, m_tail;
};

} // namespace mha_chunked
} // namespace bfx_ops
