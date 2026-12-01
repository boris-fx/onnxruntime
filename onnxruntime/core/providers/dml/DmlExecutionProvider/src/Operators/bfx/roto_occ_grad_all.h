#pragma once

#include "../../../../OperatorAuthorHelper/OperatorHelper.h"
#include "../../MLOperatorAuthorImpl.h"

#include "../../External/D3DX12/d3dx12.h"
#include <d3d12.h>

#include <wrl/client.h>
#include <wrl/implements.h>

#include <algorithm>
#include <sstream>

#include "bfx_ops.h"
#include "d3d_util.h"
#include "roto_common.h"

using namespace Microsoft::WRL;

namespace bfx_ops {

// The shader headers are produced using "GenerateShaders.bat"
#include "roto_occ_grad_all_hlsl.h"
#include "roto_occ_grad_reduce_hlsl.h"

// bfx::roto_OccGradAll, DirectML/D3D12 implementation - roto_OccGrad for EVERY object's every
// frame of a batch in one node, which is what the refine runs (ml_sdk repo: Refine.h runChunkAll,
// src/Backend/ort/customops/roto_all_objects_ort.hpp for the CPU/CUDA twin).
//
// TWO dispatches, as roto_occ_grad.h: scatter into private partial rows (roto_occ_grad_all.hlsl,
// in one of two variants - with the culled nearest-segment scan or with the brute one),
// then the reduce - which is roto_occ_grad's own reduce shader, the partials layout being the same
// with the entry in the frame's place.
//
// The op's identity is a CONTRACT with python/roto/refine_graph.py (OCC_GRAD_ALL_OPTYPE and its
// schema in onnx_translation_table); the matching schema is in
// onnxruntime/core/graph/dml_ops/dml_defs.cc.
//
// Inputs: curves (E,Smax,2), pts_all (Q,P,2), own (E,P) u8, present (E) u8, tgt_all (Q,P) u8,
// wgt_all (Q,P) f16, log1m_all (Q,P), dldu_all (Q,P), ent (E,2) int32, ent_box (E,4), sharpness,
// neighbor_weight, own_weight, own_total, grp_box (Q, ceil(P/256), 4); attribute ext.
// Outputs: d_curves (E,Smax,2), own_loss (1).
//
// THE INPUT LIST IS THE UNION OF WHAT THE TWO MODES NEED - see roto_occ_grad.h. Nothing below may
// inspect an input the selected mode does not read: in ext mode own is a 1-element dummy.
class roto_occ_grad_all : public custom_op2
{
public:
    const static inline char* op_name = "roto_OccGradAll";

    static std::vector<std::vector<uint32_t>> infer_shapes(IMLOperatorShapeInferenceContext* ctx)
    {
        MLShapeInferenceContext ctx_(ctx);
        OperatorHelper::KernelInformationAdapter kernelInfo{ctx_};
        OperatorHelper::ShapeInformationAdapter shapeInfo{ctx_};

        ML_CHECK_VALID_ARGUMENT(shapeInfo.GetInputTensorDimensionCount(0) == 3,
                                "roto_OccGradAll: expected rank-3 curves (E,Smax,2)");

        // d_curves has the curves' shape; own_loss is rank 1, NOT rank 0 - see roto_occ_grad.h
        return {shapeInfo.GetInputTensorShape(0), {1}};
    }

    explicit roto_occ_grad_all(IMLOperatorKernelCreationContext* context) : custom_op2(context)
    {
        MLOperatorKernelCreationContext creationContext(context);
        OperatorHelper::KernelInformationAdapter kernelInfo{creationContext};
        m_ext = static_cast<int32_t>(kernelInfo.GetAttributes().GetAttribute<int64_t>("ext"));

        // NOTHING SHAPE-DEPENDENT MAY BE BUILT HERE - see roto::cachedShader
        m_shader = roto::cachedShader(m_device, roto_occ_grad_all_hlsl::cfg);
        m_shaderBrute = roto::cachedShader(m_device, roto_occ_grad_all_hlsl::cfgBrute);
        m_reduce = roto::cachedShader(m_device, roto_occ_grad_reduce_hlsl::cfg);
    }

    int numInputs() override { return 15; }
    int numOutputs() override { return 2; }

    void run(ComPtr<ID3D12GraphicsCommandList> commandList,
             IMLOperatorKernelContext* context,
             std::vector<ComPtr<ID3D12Resource>>& input_resources,
             std::vector<std::vector<uint32_t>>& input_dims,
             std::vector<ComPtr<ID3D12Resource>>& output_resources,
             std::vector<std::vector<uint32_t>>& output_dims) override
    {
        auto curves     = input_resources[0];
        auto ptsAll     = input_resources[1];
        auto own        = input_resources[2];
        auto present    = input_resources[3];
        auto tgtAll     = input_resources[4];
        auto wgtAll     = input_resources[5];
        auto log1mAll   = input_resources[6];
        auto dlduAll    = input_resources[7];
        auto ent        = input_resources[8];
        auto entBox     = input_resources[9];
        auto sharpness  = input_resources[10];
        auto neighborWt = input_resources[11];
        auto ownWt      = input_resources[12];
        auto ownTotal   = input_resources[13];
        auto grpBox     = input_resources[14];

        auto dCurves = output_resources[0];
        auto ownLoss = output_resources[1];

        const roto::AllShapes d = roto::checkAllShapes(
            input_dims[0], input_dims[1], input_dims[8], input_dims[9], input_dims[14]);
        const uint32_t E = d.E;
        const uint32_t Smax = d.Smax;
        const uint32_t P = d.P;

        // own / present are only checked in own mode: in ext mode they are dummy bindings
        if (m_ext == 0)
        {
            const auto& ownShape = input_dims[2];
            const auto& presShape = input_dims[3];
            ML_CHECK_VALID_ARGUMENT(ownShape.size() == 2 && ownShape[0] == E && ownShape[1] == P,
                                    "roto_OccGradAll: own must be (E,P)");
            ML_CHECK_VALID_ARGUMENT(presShape.size() == 1 && presShape[0] == E,
                                    "roto_OccGradAll: present must be (E)");
        }

        const uint32_t slots = Smax * 2;
        const uint32_t rowStride = slots + 1;      // + this block's own-loss partial

        // blocksX is CAPPED - see roto_occ_grad_hlsl.h - and capped again by what the partials
        // temporary may cost: E is objects x frames here. Each block grid-strides over P, so any
        // width >= 1 is the same result. At least 1 even when P is 0, so that the shader still
        // writes its zeroed rows and the reduce produces the zeros that ARE the answer there.
        uint32_t blocksX = 0;
        if (E != 0 && Smax != 0)
        {
            blocksX = std::max(1u, std::min<uint32_t>(roto::gridFor(P, ROTO_OGA_BLOCK),
                                                      ROTO_OGA_MAX_BLOCKS_X));
            const uint64_t perBlock = static_cast<uint64_t>(E) * rowStride;
            const uint64_t fit = ROTO_OGA_MAX_PARTIAL_FLOATS / std::max<uint64_t>(perBlock, 1ull);
            blocksX = static_cast<uint32_t>(std::max<uint64_t>(1ull, std::min<uint64_t>(blocksX, fit)));
        }

        const uint64_t partialFloats = static_cast<uint64_t>(blocksX) * E * rowStride;
        ML_CHECK_VALID_ARGUMENT(partialFloats * sizeof(float) < 0xFFFFFFFFull,
                                "roto_OccGradAll: the partials temporary would pass 4 GB");
        const size_t partialBytes =
            static_cast<size_t>(std::max<uint64_t>(partialFloats, 1ull) * sizeof(float));

        ComPtr<IUnknown> tempUnknown;
        ORT_THROW_IF_FAILED(context->AllocateTemporaryData(partialBytes, tempUnknown.GetAddressOf()));
        ComPtr<ID3D12Resource> partials;
        ORT_THROW_IF_FAILED(tempUnknown.As(&partials));

        if (blocksX > 0)
        {
            roto::checkDispatchGrid(blocksX, E, op_name);

            const int useSlab = (slots <= ROTO_OGA_MAX_SLAB_FLOATS) ? 1 : 0;

            // the culled scan or the brute one: two shaders, picked per call - see roto::segCull
            const bool segCull = roto::segCull(
                m_ext != 0 ? roto::SegCullUse::GradExt : roto::SegCullUse::GradOwn, Smax);

            roto_occ_grad_all_hlsl::constants c{
                static_cast<int>(E),
                static_cast<int>(Smax),
                static_cast<int>(P),
                m_ext,
                static_cast<int>(blocksX),
                useSlab,
                roto::cullGroups() ? 1 : 0,
                segCull ? 1 : 0};

            (segCull ? m_shader : m_shaderBrute)->run(
                commandList,
                {blocksX, E},
                {curves, ptsAll, own, present, tgtAll, wgtAll, log1mAll, dlduAll, ent, entBox,
                 sharpness, neighborWt, ownWt, ownTotal, grpBox, partials},
                &c);
        }

        // The reduce runs UNCONDITIONALLY - both outputs are WRITTEN rather than accumulated, and
        // ORT hands back dirty buffers. See roto_occ_grad.h. F = E, S = Smax: the padding past an
        // entry's own S sums rows the scatter zeroed, so it comes out zero.
        roto_occ_grad_reduce_hlsl::constants rc{
            static_cast<int>(E),
            static_cast<int>(Smax),
            static_cast<int>(blocksX)};

        const uint64_t reduceOutputs = static_cast<uint64_t>(E) * slots + 1;   // + own_loss
        const uint32_t reduceGrid = roto::gridFor(static_cast<int64_t>(reduceOutputs), ROTO_OGR_BLOCK);
        roto::checkDispatchGrid(reduceGrid, 1, op_name);

        m_reduce->run(
            commandList,
            {reduceGrid},
            {partials, dCurves, ownLoss, ownWt, ownTotal},
            &rc);
    }

private:
    int32_t m_ext = 0;

    std::shared_ptr<ComputeShader> m_shader;        // with the culled scan
    std::shared_ptr<ComputeShader> m_shaderBrute;   // without
    std::shared_ptr<ComputeShader> m_reduce;
};

} // namespace bfx_ops
