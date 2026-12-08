#include <mflashkv/cuda_file.hpp>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <limits>
#include <new>
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

using mflashkv::IoCode;
using mflashkv::Operation;
using mflashkv::kBlockBytes;

struct MFlashKVFile {
    FILE* fp = nullptr;
    uint8_t* staging = nullptr;
    size_t capacity = 0;
    int device = -1;
};

static FILE* duplicate_file(intptr_t os_file) {
#ifdef _WIN32
    HANDLE h = reinterpret_cast<HANDLE>(os_file);
    if (GetFileType(h) != FILE_TYPE_DISK) { errno = EINVAL; return nullptr; }
    HANDLE copy;
    if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &copy,
                         0, FALSE, DUPLICATE_SAME_ACCESS)) { errno = EBADF; return nullptr; }
    int fd = _open_osfhandle(reinterpret_cast<intptr_t>(copy), _O_RDWR | _O_BINARY);
    if (fd < 0) { CloseHandle(copy); return nullptr; }
    FILE* fp = _fdopen(fd, "r+b");
    if (!fp) _close(fd);
#else
    struct stat st{};
    if (fstat(static_cast<int>(os_file), &st) != 0) return nullptr;
    if (!S_ISREG(st.st_mode)) { errno = EINVAL; return nullptr; }
    int fd = dup(static_cast<int>(os_file));
    if (fd < 0) return nullptr;
    FILE* fp = fdopen(fd, "r+b");
    if (!fp) close(fd);
#endif
    return fp;
}

int mflashkv_file_open(intptr_t os_file, int device, uint32_t bytes, MFlashKVFile** out) {
    if (!out) return -EINVAL;
    *out = nullptr;
    int active;
    if (cudaGetDevice(&active) != cudaSuccess || active != device) return -EINVAL;
    if (bytes < kBlockBytes || bytes % kBlockBytes) return -EINVAL;
    auto* f = new (std::nothrow) MFlashKVFile;
    if (!f) return -ENOMEM;
    f->fp = duplicate_file(os_file);
    if (!f->fp) { int rc = -errno; delete f; return rc; }
    setvbuf(f->fp, nullptr, _IONBF, 0);
    if (cudaMallocHost(reinterpret_cast<void**>(&f->staging), bytes) != cudaSuccess) {
        fclose(f->fp); delete f; return -ENOMEM;
    }
    f->capacity = bytes;
    f->device = device;
    *out = f;
    return 0;
}

int mflashkv_file_close(MFlashKVFile* f) {
    if (!f) return 0;
    int rc = cudaFreeHost(f->staging) == cudaSuccess ? 0 : -EIO;
    if (fclose(f->fp) != 0) rc = -EIO;
    delete f;
    return rc;
}

static int copy_ready(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (cudaMemcpyAsync(dst, src, bytes, kind, stream) != cudaSuccess) return -EIO;
    return cudaStreamSynchronize(stream) == cudaSuccess ? 0 : -EIO;
}

static int disk_io(FILE* fp, Operation op, int64_t offset, uint8_t* data, size_t bytes) {
#ifdef _WIN32
    if (_fseeki64(fp, offset, SEEK_SET) != 0) return -EIO;
#else
    if (fseeko(fp, offset, SEEK_SET) != 0) return -EIO;
#endif
    const size_t transferred = op == Operation::Read ? fread(data, 1, bytes, fp)
                                                     : fwrite(data, 1, bytes, fp);
    return transferred == bytes ? 0 : -EIO;
}

int mflashkv_file_rows(MFlashKVFile* f, Operation op, const int64_t* ids, uint32_t count,
                       uint32_t row_bytes, void* device_rows, cudaStream_t stream) {
    if (!f || (op != Operation::Read && op != Operation::Write) || !row_bytes ||
        kBlockBytes % row_bytes || (count && (!ids || !device_rows))) return -EINVAL;
    int active;
    if (cudaGetDevice(&active) != cudaSuccess || active != f->device) return -EINVAL;
    const int64_t max_row = (INT64_MAX - row_bytes) / row_bytes;
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] > max_row || (ids[i] < 0 && op == Operation::Read)) return -EINVAL;
    }
    auto* device = static_cast<uint8_t*>(device_rows);
    for (size_t start = 0; start < count;) {
        const size_t n = std::min<size_t>(count - start, f->capacity / row_bytes);
        const size_t bytes = n * row_bytes;
        if (op == Operation::Write) {
            int rc = copy_ready(f->staging, device + start * row_bytes, bytes, cudaMemcpyDeviceToHost, stream);
            if (rc) return rc;
        }
        for (size_t i = 0; i < n;) {
            const int64_t id = ids[start + i];
            if (id < 0) { ++i; continue; }
            size_t end = i + 1;
            while (end < n && ids[start + end] == ids[start + end - 1] + 1) ++end;
            int rc = disk_io(f->fp, op, id * row_bytes, f->staging + i * row_bytes, (end-i) * row_bytes);
            if (rc) return rc;
            i = end;
        }
        if (op == Operation::Read) {
            int rc = copy_ready(device + start * row_bytes, f->staging, bytes, cudaMemcpyHostToDevice, stream);
            if (rc) return rc;
        }
        start += n;
    }
    return 0;
}

int mflashkv_file_batch(MFlashKVFile* f, Operation op, const mflashkv::IoRequest* req,
                        mflashkv::IoStatus* status, uint32_t count, cudaStream_t stream) {
    if (!f || (op != Operation::Read && op != Operation::Write) || (count && !req)) return -EINVAL;
    if (status) std::fill_n(status, count, mflashkv::IoStatus{});
    for (uint32_t i = 0; i < count; ++i) {
        int64_t id = static_cast<int64_t>(req[i].block_id);
        int rc = req[i].block_id > static_cast<uint64_t>((INT64_MAX-kBlockBytes)/kBlockBytes) ? -EINVAL
            : mflashkv_file_rows(f, op, &id, 1, kBlockBytes, req[i].address, stream);
        if (status) status[i].code = rc ? IoCode::TransportError : IoCode::Success;
        if (rc) return rc;
    }
    return 0;
}
