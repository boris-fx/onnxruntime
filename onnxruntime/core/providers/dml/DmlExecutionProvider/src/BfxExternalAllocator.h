// bfx: not part of upstream onnxruntime. See core/providers/dml/bfx_dml_external_allocator.h

#pragma once

#include "core/providers/dml/bfx_dml_external_allocator.h"
#include "DmlCommittedResourceWrapper.h"

namespace Dml
{
    // a buffer its kernel keeps across runs
    inline Microsoft::WRL::ComPtr<ID3D12Resource> BfxAllocPersistentResource(const BfxDmlExternalAllocator& external, size_t bytes)
    {
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        resource.Attach(external.allocPersistent(external.ctx, bytes));
        ORT_THROW_HR_IF(E_OUTOFMEMORY, !resource);
        return resource;
    }

    // for the BucketizedBufferAllocator: its buffers go back through free(). `aliased` says whether the buffer needs an
    // aliasing barrier before it is used
    inline Microsoft::WRL::ComPtr<DmlResourceWrapper> BfxAllocResourceWrapper(const BfxDmlExternalAllocator& external, size_t bytes, bool& aliased)
    {
        aliased = false;
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        resource.Attach(external.alloc(external.ctx, bytes, &aliased));
        ORT_THROW_HR_IF(E_OUTOFMEMORY, !resource);
        Microsoft::WRL::ComPtr<DmlResourceWrapper> wrapper;
        Dml::SafeMakeOrThrow<DmlCommittedResourceWrapper>(std::move(resource)).As(&wrapper);
        return wrapper;
    }
}
