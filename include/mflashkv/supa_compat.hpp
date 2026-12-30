#pragma once
// BR2xx uses supa* for the runtime and su* for the driver. The optional
// BR1xx aliases below must be enabled consistently across translation units.

#include <supa.h>
#include <supa_runtime.h>

#if defined(MFLASHKV_SUPA_V1)
// Runtime: device and memory.
#define supaSetDevice suSetDevice
#define supaMallocDevice suMallocDevice
#define supaFree suFree
#define supaMemcpy suMemcpy
#define supaMemcpyAsync suMemcpyAsync

// Runtime: streams.
#define supaStreamCreateWithFlags suStreamCreateWithFlags
#define supaStreamDestroy suStreamDestroy
#define supaStreamSynchronize suStreamSynchronize
#define supaStreamNonBlocking suStreamNonBlocking

// Runtime aliases for mapped host memory.
#define supaHostRegister suRegisterHostMemory
#define supaHostUnregister suUnregisterHostMemory
#define supaHostGetDevicePointer suHostGetDevicePointer

// Driver spelling used by the v1 runtime.
#define suMemGetAddressRange sudrvMemGetAddressRange

// Types and enum values.
#define supaStream_t suStream_t
#define supaError_t suError_t
#define supaSuccess suSuccess
#define supaMemcpyHostToDevice suMemcpyHostToDevice
#define supaMemcpyDeviceToHost suMemcpyDeviceToHost
#else
// SUPA v2 exposes device allocation as supaMalloc.
#define supaMallocDevice supaMalloc
#endif
