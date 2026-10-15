// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "precomp.h"
#include <sstream>

#include "IExecutionProvider.h"
#include "ExecutionProvider.h"
#include "core/providers/dml/OperatorAuthorHelper/MLOperatorAuthorHelper.h"
#include "FusedGraphKernel.h"
#include "GraphDescBuilder.h"
#include "core/graph/indexed_sub_graph.h"
#include "core/framework/compute_capability.h"
#include <wil/wrl.h>
#ifndef _GAMING_XBOX
#include <dxgi1_6.h>
#endif
#include "GraphPartitioner.h"
#include "Operators/bfx/mha_flash_match.h"

//#define PRINT_PARTITON_INFO

using namespace Windows::AI::MachineLearning::Adapter;

namespace Dml
{
    GraphPartition* GraphPartition::GetRootMergedPartition()
    {
        return m_mergedPartition ? m_mergedPartition->GetRootMergedPartition() : this;
    }

    std::vector<onnxruntime::NodeIndex>& GraphPartition::GetNodeIndices()
    {
        assert(this == GetRootMergedPartition());
        return m_nodeIndices;
    }

    std::set<std::string>& GraphPartition::GetInputs()
    {
        assert(this == GetRootMergedPartition());
        return m_inputs;
    }

    std::set<std::string>& GraphPartition::GetOutputs()
    {
        assert(this == GetRootMergedPartition());
        return m_outputs;
    }

    bool GraphPartition::IsFinalized()
    {
        assert(this == GetRootMergedPartition());
        return m_finalized;
    }

    void GraphPartition::SetFinalized()
    {
        m_finalized = true;
    }

    bool GraphPartition::IsDmlPartition()
    {
        assert(this == GetRootMergedPartition());
        return m_isDmlPartition;
    }

    bool GraphPartition::IsDmlGraphPartition()
    {
        assert(this == GetRootMergedPartition());
        return m_isDmlGraphPartition;
    }

    void GraphPartition::SetIsDmlPartition(bool isDmlPartition)
    {
        assert(this == GetRootMergedPartition());
        m_isDmlPartition = isDmlPartition;
    }

    void GraphPartition::SetIsDmlGraphPartition(bool isDmlGraphPartition)
    {
        assert(this == GetRootMergedPartition());
        m_isDmlGraphPartition = isDmlGraphPartition;
    }

    void GraphPartition::AddNodeIndex(onnxruntime::NodeIndex index)
    {
        assert(!IsFinalized());
        assert(std::find(m_nodeIndices.begin(), m_nodeIndices.end(), index) == m_nodeIndices.end());

        m_nodeIndices.push_back(index);
    }

    void GraphPartition::AddInput(const std::string& name)
    {
        assert(!IsFinalized());
        assert(this == GetRootMergedPartition());
        m_inputs.insert(name);
    }

    void GraphPartition::AddOutput(const std::string& name)
    {
        assert(this == GetRootMergedPartition());
        m_outputs.insert(name);
    }

    void GraphPartition::Merge(gsl::span<GraphPartition*> partitionsToMerge)
    {
        assert(this == GetRootMergedPartition());

        for (GraphPartition* partitionToMerge : partitionsToMerge)
        {
            if (partitionToMerge->GetRootMergedPartition() == this)
            {
                continue;
            }

            assert(!partitionToMerge->IsFinalized());
            assert(partitionToMerge->IsDmlPartition() == IsDmlPartition());
            assert(partitionToMerge->IsDmlGraphPartition() == IsDmlGraphPartition());

            partitionToMerge->m_mergedPartition = this;

            m_nodeIndices.insert(m_nodeIndices.begin(), partitionToMerge->m_nodeIndices.begin(), partitionToMerge->m_nodeIndices.end());
            m_inputs.insert(partitionToMerge->m_inputs.begin(), partitionToMerge->m_inputs.end());
            m_outputs.insert(partitionToMerge->m_outputs.begin(), partitionToMerge->m_outputs.end());
        }
    }

    // Adds the outputs of a node to the specified partition
    void AddNodeOutputsToPartitionMap(
        const onnxruntime::Node& node,
        GraphPartition* partition,
        std::unordered_map<std::string, GraphPartition*>& nodeNameToPartitionMap
    )
    {
        for (uint32_t i = 0; i < node.OutputDefs().size(); ++i)
        {
            const auto* arg = node.OutputDefs()[i];
            if (arg->Exists())
            {
                nodeNameToPartitionMap[arg->Name()] = partition;
            }
        }
    };

    // Gets properties of the registration for a node
    void GetRegistrationProperties(
        const onnxruntime::GraphViewer& graph,
        const onnxruntime::Node& node,
        const onnxruntime::IExecutionProvider::IKernelLookup& kernel_lookup,
        uint32_t supportedDeviceDataTypeMask, // Each bit corresponds to each DML_TENSOR_DATA_TYPE.
        const InternalRegistrationInfoMap& internalRegInfoMap,
        _In_opt_ const std::unordered_map<std::string, GraphPartition*>* nodeNameToPartitionMap,
        _Inout_ std::unordered_map<const onnxruntime::Node*, GraphNodeProperties>& dmlNodePropertyMap,
        _Inout_ std::unordered_set<std::string>& requiredInitializerMap,
        _Inout_ std::unordered_set<std::string>& dynamicCpuInputMap,
        bool allowDmlGraphDynamicShapes,
        _Out_ bool* isDmlGraphNode
        )
    {
        *isDmlGraphNode = false;

        // Get the kernel creation info for the registration, and check if it carries the property
        // set during registration of kernels that support DML graph node usage.
        auto graphNodeProperty = dmlNodePropertyMap.insert(std::make_pair(&node, GraphNodeProperties()));

        // Ensure that shape information is known statically for the inputs and outputs of the node,
        // which is required for MLGraph compilation.
        const onnxruntime::KernelCreateInfo* createInfo = kernel_lookup.LookUpKernel(node);
        assert(createInfo != nullptr);  // since GetRegistrationProperties is called only when node is a DML node

        auto regInfoIter = internalRegInfoMap.find(createInfo->kernel_def.get());
        if (regInfoIter != internalRegInfoMap.end())
        {
            auto internalRegInfo = regInfoIter->second;

            if (internalRegInfo && internalRegInfo->graphNodeFactoryRegistration)
            {
                if (allowDmlGraphDynamicShapes)
                {
                    for (uint32_t inputIndex : internalRegInfo->requiredConstantCpuInputs)
                    {
                        if (inputIndex >= node.InputDefs().size() || !node.InputDefs()[inputIndex]->Exists())
                        {
                            continue;
                        }

                        const onnx::TensorProto* tensor = nullptr;
                        const std::string& inputName = node.InputDefs()[inputIndex]->Name();

                        if (graph.GetInitializedTensor(inputName, tensor))
                        {
                            requiredInitializerMap.insert(inputName);
                        }
                        else
                        {
                            dynamicCpuInputMap.insert(inputName);
                        }
                    }

                    std::optional<uint32_t> requiredInputCount = internalRegInfo->graphNodeFactoryRegistration->requiredInputCount;
                    if (requiredInputCount == std::nullopt || *requiredInputCount == node.InputDefs().size())
                    {
                        *isDmlGraphNode = true;
                        graphNodeProperty.first->second.internalRegInfo = internalRegInfo;
                    }
                }
                else
                {
                    bool requiredCpuInputsConstant = true;
                    for (uint32_t inputIndex : internalRegInfo->requiredConstantCpuInputs)
                    {
                        if (inputIndex >= node.InputDefs().size() || !node.InputDefs()[inputIndex]->Exists())
                        {
                            continue;
                        }

                        const onnx::TensorProto* tensor = nullptr;
                        const std::string& inputName = node.InputDefs()[inputIndex]->Name();

                        if (!graph.GetInitializedTensor(inputName, tensor))
                        {
                            requiredCpuInputsConstant = false;
                            break;
                        }

                        requiredInitializerMap.insert(inputName);
                    }

                    std::optional<uint32_t> requiredInputCount = internalRegInfo->graphNodeFactoryRegistration->requiredInputCount;
                    if (requiredCpuInputsConstant &&
                        TryGetStaticInputShapes( node, graphNodeProperty.first->second.inputShapes) &&
                        !ContainsEmptyDimensions(graphNodeProperty.first->second.inputShapes, internalRegInfo->requiredConstantCpuInputs) &&
                        TryGetStaticOutputShapes(node, graphNodeProperty.first->second.outputShapes) &&
                        !ContainsEmptyDimensions(graphNodeProperty.first->second.outputShapes, internalRegInfo->requiredConstantCpuInputs) &&
                        (requiredInputCount == std::nullopt || *requiredInputCount == node.InputDefs().size()))
                    {
                        *isDmlGraphNode = true;
                        graphNodeProperty.first->second.internalRegInfo = internalRegInfo;
                    }
                }
            }
        }
    }

    // Creates a partition for a node which is not a DML graph node, and finalizes partitions
    // which are inputs of the new partition.
    std::unique_ptr<GraphPartition> CreatePartitionAndFinalizeInputs(
        const onnxruntime::Node& node,
        bool isDmlNode,
        bool isDmlGraphPartitionNode,
        std::unordered_map<std::string, GraphPartition*>& nodeNameToPartitionMap
    )
    {
        std::unique_ptr<GraphPartition> partition = std::make_unique<GraphPartition>();
        partition->SetIsDmlGraphPartition(isDmlGraphPartitionNode);
        partition->SetIsDmlPartition(isDmlNode);
        partition->AddNodeIndex(node.Index());

        for (uint32_t i = 0; i < node.InputDefs().size(); ++i)
        {
            const auto* arg = node.InputDefs()[i];
            if (arg->Exists())
            {
                const std::string& argName = arg->Name();

                if (nodeNameToPartitionMap.find(argName) != nodeNameToPartitionMap.end())
                {
                    // Finalize the partition which contains an input to a non-DML-graph partition.
                    // The connections from that partition to other partitions, such as this one,
                    // must become outputs of that partition.  As subsequent downstream nodes of
                    // the finalized partition are visited, other outputs will subsequently be
                    // added to the partition, too.
                    GraphPartition* inputPartition = nodeNameToPartitionMap[argName]->GetRootMergedPartition();
                    inputPartition->SetFinalized();
                    inputPartition->AddOutput(argName);
                }

                partition->AddInput(argName);
            }
        }

        // BFX: the values a subgraph reads from this graph by name are inputs too: the partition making one must
        // export it, and an initializer it reads is not this partition's alone to take
        for (const auto* arg : node.ImplicitInputDefs())
        {
            const std::string& argName = arg->Name();
            auto inputPartition = nodeNameToPartitionMap.find(argName);
            if (inputPartition != nodeNameToPartitionMap.end())
            {
                inputPartition->second->GetRootMergedPartition()->SetFinalized();
                inputPartition->second->GetRootMergedPartition()->AddOutput(argName);
            }
            partition->AddInput(argName);
        }

        partition->SetFinalized();
        AddNodeOutputsToPartitionMap(node, partition.get(), nodeNameToPartitionMap);

        return partition;
    }

    // Get the partitions which are inputs to the specified node and which are not finalized.
    std::vector<GraphPartition*> GetNonFinalizedInputPartitions(
        const onnxruntime::Node& node,
        std::unordered_map<std::string, GraphPartition*>& nodeNameToPartitionMap
    )
    {
        std::vector<GraphPartition*> inputNonFinalPartitions;

        for (uint32_t i = 0; i < node.InputDefs().size(); ++i)
        {
            const auto* arg = node.InputDefs()[i];
            if (arg->Exists())
            {
                const std::string& argName = arg->Name();

                if (nodeNameToPartitionMap.find(argName) == nodeNameToPartitionMap.end())
                {
                    // Must be source node
                    continue;
                }

                GraphPartition* inputPartition = nodeNameToPartitionMap[argName]->GetRootMergedPartition();

                if (!inputPartition->IsFinalized())
                {
                    inputNonFinalPartitions.push_back(inputPartition);
                }
            }
        }

        return inputNonFinalPartitions;
    }

    // Add graph outputs of the new node to a partition.
    void AddGraphOutputsFromNodeToPartition(
        const onnxruntime::Node& node,
        const std::set<std::string>& graphOutputs,
        GraphPartition* partition
    )
    {
        for (uint32_t i = 0; i < node.OutputDefs().size(); ++i)
        {
            const auto* arg = node.OutputDefs()[i];
            if (arg->Exists())
            {
                if (graphOutputs.find(arg->Name()) != graphOutputs.end())
                {
                    partition->AddOutput(arg->Name());
                }
            }
        }
    }

    std::unique_ptr<GraphPartition> CreateNewPartitionWithFinalizedInputPartitions(
        const onnxruntime::Node& node,
        const std::set<std::string>& graphOutputs,
        std::unordered_map<std::string, GraphPartition*>& nodeNameToPartitionMap
    )
    {
        std::unique_ptr<GraphPartition> partition = std::make_unique<GraphPartition>();
        partition->SetIsDmlGraphPartition(true);
        partition->SetIsDmlPartition(true);
        partition->AddNodeIndex(node.Index());

        // Inputs of the partition are added when partitions are created and extended when
        // nodes are added with inputs which are not inside the partition
        for (uint32_t i = 0; i < node.InputDefs().size(); ++i)
        {
            const auto* arg = node.InputDefs()[i];
            if (arg->Exists())
            {
                partition->AddInput(arg->Name());

                auto inputPartition = nodeNameToPartitionMap.find(arg->Name());
                if (inputPartition != nodeNameToPartitionMap.end())
                {
                    inputPartition->second->GetRootMergedPartition()->AddOutput(arg->Name());
                }
            }
        }

        // Outputs of the partition are initially set to node outputs which are also
        // graph outputs.  They are extended when adding other node with the graph
        // outputs from those nodes.  They are also extended when a partition
        // consumes an input from the current partition.
        AddGraphOutputsFromNodeToPartition(node, graphOutputs, partition.get());

        AddNodeOutputsToPartitionMap(node, partition.get(), nodeNameToPartitionMap);

        return partition;
    }

    // Whether any operator in the model contains a subgraph.  This is true
    // if the graph being partitioned is itself within a subgraph, or contains
    // an operator with a subgraph.
    bool ContainsSubgraph(const onnxruntime::GraphViewer& graph)
    {
        const std::vector<onnxruntime::NodeIndex>& toplogicalOrder = graph.GetNodesInTopologicalOrder();

        for (size_t nodeIndex : toplogicalOrder)
        {
            const onnxruntime::Node& node = *graph.GetNode(nodeIndex);
            if (node.ContainsSubgraph())
            {
                return true;
            }
        }

        return false;
    }

    //
    // A simple graph partitioning algorithm is used:
    //
    // - If a node has any input which is already in a graph, and that graph is not finalized,
    //   then the node and all such input graphs are merged.
    //
    // - Once a node has an output which cannot be merged with its graph, its graph is marked
    //   as final, which disallows its future extensions.  This ensures that no indirect
    //   downstream dependencies of the external output node are later merged.
    //
    // BFX: opt-in partition census, off unless BFX_DML_PARTITION_CENSUS is set in the
    // environment. Whether a node clears GetRegistrationProperties' static-shape gate decides
    // whether it is FUSED into one DML graph dispatch or dispatched alone, and that single fact
    // dominates the runtime of a dynamically-shaped graph - a fully dynamic model can end up with
    // one partition PER NODE. Nothing else reports it: ORT's own "Node placements" log says which
    // EP took a node, not whether the DML EP could fuse it. Read with free_dim_overrides on and
    // off to see what pinning an axis actually bought.
    static bool bfxEnvFlag(const char* name, bool fallback)
    {
        size_t len = 0;
        char* v = nullptr;
        const bool present = _dupenv_s(&v, &len, name) == 0 && v != nullptr && len > 1;
        const bool on = present ? v[0] != '0' : fallback;
        free(v);
        return on;
    }

    static bool bfxCensusEnabled()
    {
        static const bool enabled = bfxEnvFlag("BFX_DML_PARTITION_CENSUS", false);
        return enabled;
    }

    // BFX: fuse around Scan/Loop/If nodes too (their implicit inputs are handled in CreatePartitionAndFinalizeInputs).
    // Upstream fuses nothing in such a graph, and records the whole run into one command list.
    // BFX_DML_SUBGRAPH_FUSION=0 for upstream's behaviour.
    static bool bfxSubgraphFusionEnabled()
    {
        static const bool enabled = bfxEnvFlag("BFX_DML_SUBGRAPH_FUSION", true);
        return enabled;
    }

    // BFX: a fused partition runs as one submission, and Windows resets the device when one runs past TdrDelay (2 s
    // by default). So a partition is closed once its estimated cost reaches BFX_DML_PARTITION_MAX_MS (0 = no cap) of
    // a slow reference device: BFX_DML_PARTITION_TFLOPS for MatMul/Gemm/Conv FLOPs, BFX_DML_PARTITION_GBPS for the
    // bytes every node reads and writes.
    static double bfxEnvNumber(const char* name, double fallback)
    {
        size_t len = 0;
        char* v = nullptr;
        double r = fallback;
        if (_dupenv_s(&v, &len, name) == 0 && v != nullptr && len > 1) { r = atof(v); }
        free(v);
        return r;
    }

    static double bfxPartitionMaxUs()
    {
        static const double v = bfxEnvNumber("BFX_DML_PARTITION_MAX_MS", 250.0) * 1e3;
        return v;
    }

    static double bfxNodeCostUs(const onnxruntime::Node& node, const GraphNodeProperties& props)
    {
        static const double flopsPerUs = bfxEnvNumber("BFX_DML_PARTITION_TFLOPS", 1.0) * 1e6;
        static const double bytesPerUs = bfxEnvNumber("BFX_DML_PARTITION_GBPS", 100.0) * 1e3;
        const auto& ins = props.inputShapes;
        const auto& outs = props.outputShapes;
        auto count = [](const std::vector<uint32_t>& shape) {
            double n = 1;
            for (uint32_t d : shape) { n *= d; }
            return n;
        };
        const auto* type = node.InputDefs().empty() ? nullptr : node.InputDefs()[0]->TypeAsProto();
        const bool half = type && type->has_tensor_type() && type->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        double bytes = 0;
        for (size_t i = 0; i < ins.EdgeCount(); i++) { bytes += count(ins.GetShape(i)); }
        for (size_t i = 0; i < outs.EdgeCount(); i++) { bytes += count(outs.GetShape(i)); }
        bytes *= half ? 2 : 4;

        double flops = 0;
        const std::string& op = node.OpType();
        if (outs.EdgeCount() > 0 && ins.EdgeCount() > 1 && !ins.GetShape(0).empty())
        {
            const double out = count(outs.GetShape(0));
            const auto& a = ins.GetShape(0);
            const auto& w = ins.GetShape(1);
            if (op.find("ConvTranspose") != std::string::npos && w.size() > 1)
            {
                flops = 2 * count(a) * count(std::vector<uint32_t>(w.begin() + 1, w.end()));
            }
            else if (op.find("Conv") != std::string::npos && w.size() > 1)
            {
                flops = 2 * out * count(std::vector<uint32_t>(w.begin() + 1, w.end()));
            }
            else if (op.find("MatMul") != std::string::npos || op.find("Gemm") != std::string::npos)
            {
                const auto* attr = node.GetAttributes().count("K") ? &node.GetAttributes().at("K") : nullptr;
                double k = attr ? static_cast<double>(attr->i()) : a.back();
                const auto* transA = node.GetAttributes().count("transA") ? &node.GetAttributes().at("transA") : nullptr;
                if (transA && transA->i() && a.size() >= 2) { k = a[a.size() - 2]; }
                flops = 2 * out * k;
            }
        }
        return flops / flopsPerUs + bytes / bytesPerUs;
    }

    std::vector<std::unique_ptr<GraphPartition>>
    BuildPartitions(
        const onnxruntime::GraphViewer& graph,
        const InternalRegistrationInfoMap& internalRegInfoMap,
        const onnxruntime::IExecutionProvider::IKernelLookup& kernel_lookup,
        uint32_t supportedDeviceDataTypeMask, // Each bit corresponds to each DML_TENSOR_DATA_TYPE.
        std::unordered_map<const onnxruntime::Node*, GraphNodeProperties>& graphNodePropertyMap,
        std::unordered_set<std::string>& requiredInitializerMap,
        std::unordered_set<std::string>& dynamicCpuInputMap,
        gsl::span<const onnxruntime::NodeIndex> additionalSplittingNodes,
        const std::unordered_map<std::string, const onnxruntime::NodeArg*>& implicitInputs,
        bool allowDmlGraphDynamicShapes)
    {
        // Nodes are uniquely identified by the name of their first output argument
        std::vector<std::unique_ptr<GraphPartition>> partitions;
        std::unordered_map<std::string, GraphPartition*> nodeNameToPartitionMap;

        // Get the list of node indices in toplogical order, so nodes are visited before.
        // downstream nodes consuming them.
        const std::vector<onnxruntime::NodeIndex>& toplogicalOrder = graph.GetNodesInTopologicalOrder();

        // Construct sets with graph inputs and outputs for fast lookup later.
        std::set<std::string> graphInputs;
        std::set<std::string> graphOutputs;

        for (const auto* arg : graph.GetInputsIncludingInitializers())
        {
            graphInputs.insert(arg->Name());
        }

        // If a model contains an intializer which is not also a graph input, it will not be returned
        // by GetInputsIncludingInitializers above.  Such models would be invalid, however they loaded
        // in RS5.  For compatibility, this ensures that such models continue to load.  This is
        // verified by an ONNX conformance test for Add.
        for (const auto& arg : graph.GetAllInitializedTensors())
        {
            // This adds the initializer to the input set if it didn't already exist.
            graphInputs.insert(arg.first);
        }

        for (const auto* arg : graph.GetOutputs())
        {
            graphOutputs.insert(arg->Name());
        }

        // Check whether this graph is a subgraph, or contains any node with a subgraph.
        bool containsSubgraph = ContainsSubgraph(graph);

        uint32_t splittingNodeIndex = 0;

        // BFX: partition census, opt-in. Whether a node clears GetRegistrationProperties' static-shape gate
        // decides whether it can be FUSED into one DML graph dispatch or has to be dispatched on its
        // own, which is the difference free_dim_overrides / a static export actually makes. Counting
        // it is the only way to see that from outside - there is no other log that reports it.
        size_t bfxTotalNodes = 0, bfxDmlNodes = 0, bfxDmlGraphNodes = 0, bfxCapSplits = 0;
        std::unordered_map<GraphPartition*, double> bfxCostUs;  // estimated cost of each open partition (root)
        std::vector<std::string> bfxRejected;

        // Build up partitions while traversing the graph.
        for (size_t nodeIndex : toplogicalOrder)
        {
            const onnxruntime::Node& node = *graph.GetNode(nodeIndex);

            // Whether the node is implemented through DML.
            bool isDmlNode = node.GetExecutionProviderType() == onnxruntime::kDmlExecutionProvider;

            // Whether the node is implemented through DML and as a graph node, meaning it
            // can generate DML operations through a private interface for use as an MLGraph node.
            bool isDmlGraphNode = false;
            ++bfxTotalNodes;

            // Get the registration properties above and populate nodeNameToPartitionMap.
            if (isDmlNode)
            {
                GetRegistrationProperties(
                    graph,
                    node,
                    kernel_lookup,
                    supportedDeviceDataTypeMask,
                    internalRegInfoMap,
                    &nodeNameToPartitionMap,
                    graphNodePropertyMap,
                    requiredInitializerMap,
                    dynamicCpuInputMap,
                    allowDmlGraphDynamicShapes,
                    /*out*/ &isDmlGraphNode
                );
            }

            // BFX: the flash MHA kernel is a shader, not a DML operator, so its nodes cannot join a fused graph
            if (isDmlGraphNode && bfx_ops::mha_flash::nodeIsCandidate(node)) { isDmlGraphNode = false; }

            if (isDmlNode) { ++bfxDmlNodes; }
            if (isDmlGraphNode) { ++bfxDmlGraphNodes; }
            else if (bfxRejected.size() < 12) { bfxRejected.push_back(node.OpType()); }

            // Add a unique partition if graph node usage is not supported.
            //
            // Partitioning is disabled in models with subgraphs to work around issues with implicit inputs.
            // The partitioning algorithm does not currently consider such inputs. Transferring shared initializers
            // for partitions could also cause problems.  Note, operators with subgraphs are currently not efficient
            // anyhow due to CPU/GPU copies.
            if ((containsSubgraph && !bfxSubgraphFusionEnabled()) || node.ContainsSubgraph() || !isDmlGraphNode)
            {
                partitions.push_back(CreatePartitionAndFinalizeInputs(node, isDmlNode, false, nodeNameToPartitionMap));
                continue;
            }

            if (splittingNodeIndex < additionalSplittingNodes.size() && additionalSplittingNodes[splittingNodeIndex] == nodeIndex)
            {
                partitions.push_back(CreatePartitionAndFinalizeInputs(node, isDmlNode, isDmlGraphNode, nodeNameToPartitionMap));
                ++splittingNodeIndex;
                continue;
            }

            std::vector<GraphPartition*> inputNonFinalPartitions = GetNonFinalizedInputPartitions(node, nodeNameToPartitionMap);

            // BFX: past the cost cap, the partitions this node would join are closed and it starts a new one.
            // Closed, not just left: a later node joining one of them could otherwise form a cycle through this one.
            const double bfxNodeCost = bfxPartitionMaxUs() > 0 ? bfxNodeCostUs(node, graphNodePropertyMap[&node]) : 0;
            double bfxTotalCost = bfxNodeCost;
            if (!inputNonFinalPartitions.empty() && bfxPartitionMaxUs() > 0)
            {
                std::set<GraphPartition*> roots;
                for (auto* p : inputNonFinalPartitions) { roots.insert(p->GetRootMergedPartition()); }
                for (auto* r : roots) { bfxTotalCost += bfxCostUs[r]; }
                if (bfxTotalCost > bfxPartitionMaxUs() && bfxTotalCost > bfxNodeCost)
                {
                    for (auto* r : roots) { r->SetFinalized(); }
                    inputNonFinalPartitions.clear();
                    bfxTotalCost = bfxNodeCost;
                    ++bfxCapSplits;
                }
            }

            if (inputNonFinalPartitions.empty())
            {
                partitions.push_back(CreateNewPartitionWithFinalizedInputPartitions(node, graphOutputs, nodeNameToPartitionMap));
                bfxCostUs[partitions.back().get()] = bfxNodeCost;
            }
            else
            {
                // Arbitrarily pick the first non-final partition found among the inputs, and add this node
                // and its output arguments to that partition.
                GraphPartition* firstNonFinalInputPartition = inputNonFinalPartitions[0]->GetRootMergedPartition();
                firstNonFinalInputPartition->AddNodeIndex(node.Index());
                AddNodeOutputsToPartitionMap(node, firstNonFinalInputPartition, nodeNameToPartitionMap);

                // Add inputs for the new node which span partitions
                for (uint32_t i = 0; i < node.InputDefs().size(); ++i)
                {
                    const auto* arg = node.InputDefs()[i];
                    if (arg->Exists())
                    {
                        auto inputPartition = nodeNameToPartitionMap.find(arg->Name());

                        // Add the input of the current node into the partition which the node will be merged into.
                        // Skip this if the input is already merged into the same partition or is not finalized,
                        // and so will be subsequently merged below.
                        if (inputPartition != nodeNameToPartitionMap.end() &&
                            inputPartition->second->GetRootMergedPartition() != firstNonFinalInputPartition &&
                            inputPartition->second->GetRootMergedPartition()->IsFinalized())
                        {
                            // Add this input of the current node as an output of the final partition to which
                            // it belongs.
                            inputPartition->second->GetRootMergedPartition()->AddOutput(arg->Name());
                            firstNonFinalInputPartition->AddInput(arg->Name());
                        }

                        if (graphInputs.find(arg->Name()) != graphInputs.end() || implicitInputs.find(arg->Name()) != implicitInputs.end())
                        {
                            firstNonFinalInputPartition->AddInput(arg->Name());
                        }
                    }
                }

                // Add graph outputs of the new node
                AddGraphOutputsFromNodeToPartition(node, graphOutputs, firstNonFinalInputPartition);

                // Merge each other non-finalized input partition into the first one
                if (inputNonFinalPartitions.size() > 1)
                {
                    firstNonFinalInputPartition->Merge(gsl::span<GraphPartition*>(&inputNonFinalPartitions[1], inputNonFinalPartitions.size() - 1));
                }
                bfxCostUs[firstNonFinalInputPartition] = bfxTotalCost;
            }
        }

        size_t bfxFusable = 0, bfxFusedNodes = 0;
        for (const auto& part : partitions)
        {
            if (part->IsDmlGraphPartition())
            {
                ++bfxFusable;
                bfxFusedNodes += part->GetNodeIndices().size();
            }
        }
        if (bfxCensusEnabled())
        {
            std::ostringstream msg;
            msg << "[bfx] partition census: " << bfxTotalNodes << " nodes, " << bfxDmlNodes
                << " on DML, " << bfxDmlGraphNodes << " fusable -> " << partitions.size()
                << " partitions (" << bfxFusable << " fused, holding " << bfxFusedNodes
                << " nodes, " << bfxCapSplits << " closed at the cost cap). rejected op types:";
            for (const auto& t : bfxRejected) { msg << " " << t; }
            msg << std::endl;
            printf("%s", msg.str().c_str());
            fflush(stdout);
        }

        return partitions;
    }
} // namespace Dml
