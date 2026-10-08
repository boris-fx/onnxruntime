// bfx: not part of upstream onnxruntime.
//
// Lets the client allocate the D3D12 buffers a DirectML execution provider uses - for tensors, weights and operators'
// persistent resources - in place of the provider's own pool of them (BucketizedBufferAllocator). A client can then
// share one pool of buffers between all of its sessions, and knows exactly what each of them holds.
//
// Set it per session w/ the session config entry kBfxDmlExternalAllocator, *before* the DirectML execution provider is
// appended to the session options: the provider reads its config when it is appended. The value is the address of a
// BfxDmlExternalAllocator as a decimal number, and the struct, and everything it points to, must outlive the session.
//
// The allocator may hand out a buffer placed over memory another of its buffers was in before - in the same heap, at an
// overlapping offset - so that what is given back during a run can be split up and merged for requests of other sizes
// during that same run. D3D12 calls the two buffers aliased, and allows it as long as an aliasing barrier is between
// the work that uses one and the work that uses the other (ID3D12Device::CreatePlacedResource, remarks). What each
// side guarantees the other for that:
// - the allocator: the memory of a buffer it reports as aliased was only ever in buffers given back through free() by
//   the thread now asking, or in buffers no work has used since the provider last had everything it recorded executed.
// - the provider: before it records any work that uses a buffer reported as aliased, it records an aliasing barrier
//   naming that buffer (pResourceBefore NULL, pResourceAfter the buffer) on the command list that work goes on. And no
//   work it records after a call to alloc() uses a buffer the same thread gave back through free() before that call -
//   which is what makes the barrier sit after the last use of the memory's previous buffer.

#pragma once

#include <cstddef>

struct ID3D12Resource;

// the version of the struct and of what its members mean: the config entry's name carries it, so that a client and a
// provider built for different versions take no notice of each other (the provider then uses its own pool)
#define BFX_DML_EXTERNAL_ALLOCATOR_VERSION 2

struct BfxDmlExternalAllocator
{
    void* ctx;

    // A buffer of at least `bytes` bytes in a default heap, created w/ D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS in
    // D3D12_RESOURCE_STATE_COMMON - or one given back through free() before, handed out again. *aliased: whether it is
    // placed over memory other buffers were in, see above. The provider takes over the reference it is returned with.
    // nullptr if out of memory.
    ID3D12Resource* (*alloc)(void* ctx, size_t bytes, bool* aliased);

    // A buffer the provider keeps for as long as the kernel it is for exists - the weights of fused graphs (which a
    // graph fused at run time, when its input shapes change, also allocates mid-run) and operators' persistent
    // resources (which an operator compiled at run time allocates mid-run). Such a buffer is the provider's alone: a
    // new one, never aliased and never handed out again, and it lives across runs, so it should not sit in memory
    // meant to be free between them. The weights are simply released; a persistent resource comes back through free().
    ID3D12Resource* (*allocPersistent)(void* ctx, size_t bytes);

    // The provider is done with a buffer, except that GPU work it has already recorded may still use it: the buffer can
    // be handed out again for work queued behind that, but must not be destroyed before that work has completed. The
    // provider releases its own reference once this returns, so the allocator takes one to keep it.
    void (*free)(void* ctx, ID3D12Resource* resource);
};

static const char* const kBfxDmlExternalAllocator = "ep.dml.bfx_external_allocator.2";
