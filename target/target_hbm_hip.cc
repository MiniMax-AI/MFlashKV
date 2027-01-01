/* Allocation owner only, for AMD GPUs: no per-I/O work or HIP kernels on staging buffers.
 * The HIP counterpart of target_hbm.c. */
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "mflashkv/local_uapi.h"

static volatile sig_atomic_t stopping;
static void stop_signal(int) {
    stopping = 1;
}
static bool hip_ok(hipError_t status, const char* operation) {
    if (status == hipSuccess)
        return true;
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
    return false;
}
/* The initiator opens the allocation through the HIP IPC handle and checks the GPU UUID. */
static bool bind_hbm(int fd, int gpu, void* buffer, mflashkv_hbm_request request) {
    mflashkv_local_hbm h{};
    hipIpcMemHandle_t ipc;
    hipUUID uuid;
    static_assert(sizeof(uuid.bytes) == sizeof(h.ipc.gpu_uuid), "HIP UUID size");
    static_assert(sizeof(ipc) == sizeof(h.ipc.ipc_handle), "HIP IPC handle size");
    h.target = request;
    if (!hip_ok(hipIpcGetMemHandle(&ipc, buffer), "export local queues and slots") ||
        !hip_ok(hipDeviceGetUuid(&uuid, gpu), "get GPU UUID"))
        return false;
    std::memcpy(h.ipc.gpu_uuid, uuid.bytes, sizeof(h.ipc.gpu_uuid));
    std::memcpy(h.ipc.ipc_handle, &ipc, sizeof(ipc));
    const int rc = ioctl(fd, MFLASHKV_LOCAL_SET_HBM, &h);
    if (rc)
        std::perror("bind HBM");
    return rc == 0;
}
static int number(const char* text, int maximum) {
    char* end;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno || !*text || *end || value < 0 || value > maximum)
        return -1;
    return int(value);
}
int main(int argc, char** argv) {
    size_t total = 0;
    static void* buffers[MFLASHKV_QPS];
    static bool selected[MFLASHKV_QPS];
    static mflashkv_request request;
    bool bound = false;
    int fd = -1, result = 1;
    unsigned int count = 0;
    if (argc < 3) {
        std::fprintf(stderr, "target_hbm_hip GPU INDEX [QID ...]\n");
        return 2;
    }
    const int gpu = number(argv[1], 65535), index = number(argv[2], MFLASHKV_MAX_TARGETS - 1);
    if (gpu < 0 || index < 0)
        return 2;
    for (int n = 3; n < argc; n++) {
        const int qid = number(argv[n], MFLASHKV_QPS);
        if (qid <= 0 || selected[qid - 1])
            return 2;
        selected[qid - 1] = true;
    }
    struct sigaction action{};
    action.sa_handler = stop_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
    if (!hip_ok(hipSetDevice(gpu), "hipSetDevice"))
        return 1;
    {
        const char* device = std::getenv("MFLASHKV_TARGET_DEVICE");
        fd = open(device ? device : "/dev/mflashkv_target", O_RDWR | O_CLOEXEC);
    }
    if (fd < 0) {
        std::perror("open target");
        goto cleanup;
    }
    if (argc == 3) {
        request.index = index;
        request.qid = 1;
        if (ioctl(fd, MFLASHKV_QUERY, &request)) {
            std::perror("query target queues");
            goto cleanup;
        }
        if (!request.initialized_qps || request.initialized_qps > MFLASHKV_QPS) {
            std::fprintf(stderr, "invalid initialized queue count: %u\n", request.initialized_qps);
            goto cleanup;
        }
        for (unsigned int i = 0; i < request.initialized_qps; i++)
            selected[i] = true;
    }
    for (unsigned int i = 0; i < MFLASHKV_QPS; i++)
        if (selected[i]) {
            mflashkv_hbm_request h{};
            uint64_t offset = 0;
            h.index = index;
            h.qid = i + 1;
            h.dma_buf_fd = -1;
            if (stopping)
                goto cleanup;
            request = {};
            request.index = index;
            request.qid = h.qid;
            if (ioctl(fd, MFLASHKV_QUERY, &request)) {
                std::perror("query HBM geometry");
                goto cleanup;
            }
            const auto& e = request.endpoint;
            const unsigned depth = e.depth;
            if (e.abi != MFLASHKV_ABI || e.buffer_kind != MFLASHKV_BUFFER_HBM || e.buffer_slots != depth ||
                (depth != 256 && depth != 512 && depth != 1024 && depth != 2048)) {
                std::fprintf(stderr, "unsupported HBM geometry for QID %u\n", h.qid);
                goto cleanup;
            }
            const size_t bytes = MFLASHKV_HBM_BYTES(depth);
            const size_t queue_bytes = MFLASHKV_QUEUE_BYTES(depth);
            if (!hip_ok(hipExtMallocWithFlags(&buffers[i], bytes, hipDeviceMallocFinegrained),
                        "allocate fine-grained HBM") ||
                !hip_ok(hipMemset(buffers[i], 0, queue_bytes), "initialize SQ/CQ") ||
                !hip_ok(
                    hipMemset(static_cast<char*>(buffers[i]) + queue_bytes, 0xa5, MFLASHKV_DATA_BYTES(depth)),
                    "initialize HBM data") ||
                !hip_ok(hipDeviceSynchronize(), "initialize synchronization"))
                goto cleanup;
            /* The runtime exports the whole allocation, which it may have rounded up.
             * The target uses this QID's layout at offset zero. */
            if (hsa_amd_portable_export_dmabuf(buffers[i], bytes, &h.dma_buf_fd, &offset) !=
                    HSA_STATUS_SUCCESS ||
                offset) {
                std::fprintf(stderr, "export GPU DMA-BUF failed or is not at the start of its buffer\n");
                if (h.dma_buf_fd >= 0)
                    (void)hsa_amd_portable_close_dmabuf(h.dma_buf_fd);
                goto cleanup;
            }
            const bool ok = bind_hbm(fd, gpu, buffers[i], h);
            (void)hsa_amd_portable_close_dmabuf(h.dma_buf_fd);
            if (!ok)
                goto cleanup;
            bound = true;
            total += bytes;
            ++count;
        }
    std::printf("HBM READY: gpu=%d index=%d buffers=%u bytes=%zu export=hip\n", gpu, index, count, total);
    std::fflush(stdout);
    result = 0;
    while (!stopping) {
        unsigned int i = 0;
        sleep(1);
        request.index = index;
        while (i < MFLASHKV_QPS && !selected[i])
            i++;
        request.qid = i + 1;
        if (ioctl(fd, MFLASHKV_QUERY, &request)) {
            if (errno != ENODEV) {
                std::perror("query HBM target");
                result = 1;
            }
            break;
        }
    }
cleanup:
    /* Never release the allocation while SSD/RNIC DMA could still use it.
     * A failed stop deliberately keeps this owner alive for recovery. */
    if (bound) {
        std::memset(&request, 0, sizeof(request));
        request.index = index;
        while (ioctl(fd, MFLASHKV_STOP, &request)) {
            std::perror("HBM stop failed; allocation retained, retrying");
            sleep(1);
        }
    }
    if (fd >= 0)
        close(fd);
    for (unsigned int i = 0; i < MFLASHKV_QPS; i++)
        if (buffers[i] && !hip_ok(hipFree(buffers[i]), "hipFree"))
            result = 1;
    return result;
}
