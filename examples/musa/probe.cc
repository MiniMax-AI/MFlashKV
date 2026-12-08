#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <musa.h>
#include <musa_runtime_api.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <unistd.h>

// No connection, MMIO writes or SSD access. Success is a prerequisite, not a
// claim that the GPU can post and complete a verbs operation.
int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: probe LOCAL_MLX5_DEVICE\n");
        return 2;
    }
    int count = 0;
    musaDeviceProp prop{};
    if (musaGetDeviceCount(&count) != musaSuccess || count != 1 ||
        musaGetDeviceProperties(&prop, 0) != musaSuccess || musaSetDevice(0) != musaSuccess) {
        std::fprintf(stderr, "Expose exactly the leased GPU\n");
        return 1;
    }
    std::printf("gpu=%s arch=%d.%d\n", prop.name, prop.major, prop.minor);
    auto** devices = ibv_get_device_list(nullptr);
    ibv_context* nic = nullptr;
    for (int i = 0; devices && devices[i]; ++i)
        if (!std::strcmp(ibv_get_device_name(devices[i]), argv[1]))
            nic = ibv_open_device(devices[i]);
    if (devices)
        ibv_free_device_list(devices);
    if (!nic) {
        std::perror("open HCA");
        return 1;
    }
    auto* pd = ibv_alloc_pd(nic);
    void* page = nullptr;
    constexpr size_t size = 65536;
    if (!pd || musaMalloc(&page, size) != musaSuccess)
        return 1;
    auto* mr = ibv_reg_mr(pd, page, size, IBV_ACCESS_LOCAL_WRITE);
    std::printf("peer-memory MR: %s\n", mr ? "ok" : std::strerror(errno));
    int fd = -1;
    auto exp = muMemGetHandleForAddressRange(&fd, reinterpret_cast<MUdeviceptr>(page), size,
                                             MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    auto* dma = exp == MUSA_SUCCESS ? ibv_reg_dmabuf_mr(pd, 0, size, reinterpret_cast<uintptr_t>(page), fd,
                                                        IBV_ACCESS_LOCAL_WRITE)
                                    : nullptr;
    std::printf("DMA-BUF export=%d MR=%s\n", int(exp), dma ? "ok" : "unavailable");
    auto* uar = mlx5dv_devx_alloc_uar(nic, MLX5DV_UAR_ALLOC_TYPE_NC);
    bool mapped = false;
    if (uar) {
        void* gpu = nullptr;
        const long ps = sysconf(_SC_PAGESIZE);
        auto rc = musaHostRegister(uar->base_addr, ps, musaHostRegisterMapped | musaHostRegisterIoMemory);
        if (rc == musaSuccess) {
            rc = musaHostGetDevicePointer(&gpu, uar->base_addr, 0);
            mapped = rc == musaSuccess && gpu;
            if (musaHostUnregister(uar->base_addr) != musaSuccess)
                return 1;
        }
        std::printf("UAR IO mapping: %s\n", musaGetErrorString(rc));
        mlx5dv_devx_free_uar(uar);
    } else {
        std::printf("private UAR: %s\n", std::strerror(errno));
    }
    const bool supported = mapped && (mr || dma);
    if ((dma && ibv_dereg_mr(dma)) || (mr && ibv_dereg_mr(mr)))
        return 1;
    if (fd >= 0)
        close(fd);
    if (musaFree(page) != musaSuccess || ibv_dealloc_pd(pd) || ibv_close_device(nic))
        return 1;
    return supported ? 0 : 77;
}
