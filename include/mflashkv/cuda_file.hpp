#pragma once
#include "batch.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#  ifdef MFLASHKV_FILE_BUILD
#    define MFLASHKV_FILE_API __declspec(dllexport)
#  else
#    define MFLASHKV_FILE_API __declspec(dllimport)
#  endif
#else
#  define MFLASHKV_FILE_API __attribute__((visibility("default")))
#endif

// Local filesystem transport. One caller per context; the GPU and stream must
// belong to the current device. Calls complete synchronously, outside graph capture.
// The fd (POSIX) or HANDLE (Windows) belongs to the caller and stays open.
// The context duplicates it. Give each context its own ordinary scratch file.
struct MFlashKVFile;
extern "C" {
MFLASHKV_FILE_API int mflashkv_file_open(intptr_t os_file, int device, uint32_t staging_bytes,
                                        MFlashKVFile** out);
MFLASHKV_FILE_API int mflashkv_file_close(MFlashKVFile* file);
// Host descriptors, device payload. Status, when supplied, is host memory.
MFLASHKV_FILE_API int mflashkv_file_batch(MFlashKVFile*, mflashkv::Operation,
                                         const mflashkv::IoRequest*, mflashkv::IoStatus*,
                                         uint32_t count, cudaStream_t);
// Packed token rows share 4 KiB blocks. IDs are host memory, GPU payload rows
// are consecutive. Negative IDs skip padding on write; reads require valid IDs.
MFLASHKV_FILE_API int mflashkv_file_rows(MFlashKVFile*, mflashkv::Operation,
                                        const int64_t* ids, uint32_t count, uint32_t row_bytes,
                                        void* device_rows, cudaStream_t);
}
