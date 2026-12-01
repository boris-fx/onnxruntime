#pragma once

#include "../../../../OperatorAuthorHelper/OperatorHelper.h"
#include "../../MLOperatorAuthorImpl.h"

#include "../../External/D3DX12/d3dx12.h"
#include <d3d12.h>

#include <wrl/client.h>
#include <wrl/implements.h>

#include <sstream>

#include "bfx_ops.h"
#include "d3d_util.h"
#include "roto_common.h"

using namespace Microsoft::WRL;

namespace bfx_ops {

// The shader header is produced using "GenerateShaders.bat"
#include "roto_union_forward_all_hlsl.h"

// bfx::roto_UnionForwardAll, DirectML/D3D12 implementation - roto_UnionForward for EVERY object of
// a batch in one node, which is what the refine runs (ml_sdk repo: Refine.h runUnionAll,
// src/Backend/ort/customops/roto_all_objects_ort.hpp for the CPU/CUDA twin).
//
// The op's identity is a CONTRACT with python/roto/refine_graph.py (UNION_FORWARD_ALL_OPTYPE and
// its schema in onnx_translation_table), and the matching schema is declared in
// onnxruntime/core/graph/dml_ops/dml_defs.cc.
//
// Inputs: log1m_in (Q,P), curves (E,Smax,2), pts_all (Q,P,2), ent (E,2) int32, row_ent (Q+1+E)
// int32, ent_box (E,4), sharpness, grp_box (Q, ceil(P/256), 4). Output: log1m_out (Q,P).
//
// IN PLACE: the host binds the output to the input's own buffer. That shows up here as the two
// tensors having the SAME ID3D12Resource, and the shader is told (it then writes nothing where no
// entry reaches). Out of place it copies through.
class roto_union_forward_all : public custom_op2
{
public:
    const static inline char* op_name = "roto_UnionForwardAll";

    static std::vector<std::vector<uint32_t>> infer_shapes(IMLOperatorShapeInferenceContext* ctx)
    {
        MLShapeInferenceContext ctx_(ctx);
        OperatorHelper::KernelInformationAdapter kernelInfo{ctx_};
        OperatorHelper::ShapeInformationAdapter shapeInfo{ctx_};

        ML_CHECK_VALID_ARGUMENT(shapeInfo.GetInputTensorDimensionCount(0) == 2,
                                "roto_UnionForwardAll: expected a rank-2 accumulator (Q,P)");
        return {shapeInfo.GetInputTensorShape(0)};
    }

    explicit roto_union_forward_all(IMLOperatorKernelCreationContext* context) : custom_op2(context)
    {
        // NOTHING SHAPE-DEPENDENT MAY BE BUILT HERE - see roto::cachedShader
        m_shader = roto::cachedShader(m_device, roto_union_forward_all_hlsl::cfg);
    }

    int numInputs() override { return 8; }
    int numOutputs() override { return 1; }

    void run(ComPtr<ID3D12GraphicsCommandList> commandList,
             IMLOperatorKernelContext* context,
             std::vector<ComPtr<ID3D12Resource>>& input_resources,
             std::vector<std::vector<uint32_t>>& input_dims,
             std::vector<ComPtr<ID3D12Resource>>& output_resources,
             std::vector<std::vector<uint32_t>>& output_dims) override
    {
        auto log1mIn   = input_resources[0];
        auto curves    = input_resources[1];
        auto ptsAll    = input_resources[2];
        auto ent       = input_resources[3];
        auto rowEnt    = input_resources[4];
        auto entBox    = input_resources[5];
        auto sharpness = input_resources[6];
        auto grpBox    = input_resources[7];
        auto log1mOut  = output_resources[0];

        const auto& accShape = input_dims[0];   // (Q, P)
        const roto::AllShapes d = roto::checkAllShapes(
            input_dims[1], input_dims[2], input_dims[3], input_dims[5], input_dims[7]);

        ML_CHECK_VALID_ARGUMENT(accShape.size() == 2 && accShape[0] == d.Q && accShape[1] == d.P,
                                "roto_UnionForwardAll: the accumulator (Q,P) disagrees with the points (Q,P,2)");
        const auto& rowShape = input_dims[4];
        ML_CHECK_VALID_ARGUMENT(rowShape.size() == 1 && rowShape[0] == d.Q + 1 + d.E,
                                "roto_UnionForwardAll: row_ent must be (Q + 1 + E)");

        if (d.Q == 0 || d.P == 0)
        {
            return;
        }

        const bool inPlace = log1mIn.Get() == log1mOut.Get();

        // no entries: the accumulator comes out as it went in
        if (d.E == 0 || d.Smax == 0)
        {
            if (!inPlace)
            {
                roto::copyCommonBuffer(commandList, log1mOut, log1mIn,
                                       static_cast<size_t>(d.Q) * d.P * sizeof(float));
            }
            return;
        }

        const uint32_t gridX = roto::gridFor(d.P, ROTO_UFA_BLOCK);
        roto::checkDispatchGrid(gridX, d.Q, op_name);

        roto_union_forward_all_hlsl::constants c{
            static_cast<int>(d.Q),
            static_cast<int>(d.Smax),
            static_cast<int>(d.P),
            inPlace ? 1 : 0,
            roto::cullGroups() ? 1 : 0,
            roto::scanFlags(roto::segCull(roto::SegCullUse::Union, d.Smax), false)};

        m_shader->run(
            commandList,
            {gridX, d.Q},
            {log1mIn, curves, ptsAll, ent, rowEnt, entBox, sharpness, grpBox, log1mOut},
            &c);
    }

private:
    std::shared_ptr<ComputeShader> m_shader;
};

} // namespace bfx_ops
