/* MUSA HBM Allocation Owner for MFlashKV TRANSPORT=local / verbs (M3a)
 * Direct MUSA equivalent of upstream target/target_hbm.c:
 *  - Allocates MFLASHKV_HBM_BYTES per selected QID on target S5000 GPU
 *  - Exports DMA-BUF fd via muMemGetHandleForAddressRange(..., DMA_BUF_FD, PCIE)
 *  - Exports MUSA IPC handle via musaIpcGetMemHandle + GPU UUID
 *  - Binds to /dev/mflashkv_target via MFLASHKV_LOCAL_SET_HBM
 *  - Holds HBM allocation alive until target is stopped cleanly
 */
#include <errno.h>
#include <fcntl.h>
#include <musa.h>
#include <musa_runtime_api.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "mflashkv/local_uapi.h"
#ifdef MFLASHKV_TARGET_VERBS
#include <infiniband/verbs.h>

static bool probe_mrs(const char *hca, int dmabuf, uintptr_t base) {
    struct ibv_device **devices = ibv_get_device_list(NULL);
    struct ibv_context *nic = NULL;
    struct ibv_pd *pd = NULL;
    struct ibv_mr *regions[3] = {};
    const size_t sizes[] = {MFLASHKV_SQ_BYTES, MFLASHKV_CQ_BYTES, MFLASHKV_DATA_BYTES};
    bool ok = false;
    if (!devices) { perror("ibv_get_device_list"); return false; }
    for (unsigned int index = 0; devices[index]; ++index) {
        if (!strcmp(ibv_get_device_name(devices[index]), hca)) {
            nic = ibv_open_device(devices[index]);
            break;
        }
    }
    if (!nic) { fprintf(stderr, "Cannot open HCA %s\n", hca); goto out; }
    pd = ibv_alloc_pd(nic);
    if (!pd) { perror("ibv_alloc_pd"); goto out; }
    size_t offset = 0;
    for (unsigned int index = 0; index < 3; ++index) {
        int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ;
        if (index != 1) access |= IBV_ACCESS_REMOTE_WRITE;
        regions[index] = ibv_reg_dmabuf_mr(pd, offset, sizes[index], base + offset, dmabuf, access);
        if (!regions[index]) {
            fprintf(stderr, "ibv_reg_dmabuf_mr hca=%s offset=%zu bytes=%zu: %s\n",
                    hca, offset, sizes[index], strerror(errno));
            goto out;
        }
        offset += sizes[index];
    }
    ok = true;
out:
    for (unsigned int index = 0; index < 3; ++index)
        if (regions[index] && ibv_dereg_mr(regions[index])) ok = false;
    if (pd && ibv_dealloc_pd(pd)) ok = false;
    if (nic && ibv_close_device(nic)) ok = false;
    ibv_free_device_list(devices);
    if (ok) printf("HBM MR PROBE: hca=%s regions=3 (userspace DMA-BUF, no SSD I/O)\n", hca);
    return ok;
}
#endif

static volatile sig_atomic_t stopping;
static void stop_signal(int sig) { (void)sig; stopping = 1; }

static bool mu_ok(MUresult st, const char *op) {
    if (st == MUSA_SUCCESS) return true;
    const char *name = "unknown";
    muGetErrorName(st, &name);
    fprintf(stderr, "%s: %s (%d)\n", op, name, (int)st);
    return false;
}

static bool rt_ok(musaError_t st, const char *op) {
    if (st == musaSuccess) return true;
    fprintf(stderr, "%s: %s (%d)\n", op, musaGetErrorString(st), (int)st);
    return false;
}

static int parse_num(const char *s, int maxv) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || !*s || *end || v < 0 || v > maxv) return -1;
    return (int)v;
}

static bool bind_hbm(int fd, int gpu, void *buffer, struct mflashkv_hbm_request req) {
    struct mflashkv_local_hbm h;
    memset(&h, 0, sizeof(h));
    h.target = req;

    musaIpcMemHandle_t ipc;
    struct musaDeviceProp prop;
    _Static_assert(sizeof(prop.uuid.bytes) == sizeof(h.ipc.gpu_uuid), "MUSA UUID size");
    _Static_assert(sizeof(ipc) == sizeof(h.ipc.ipc_handle), "MUSA IPC handle size");

    if (!rt_ok(musaGetDeviceProperties(&prop, gpu), "musaGetDeviceProperties")) return false;
    musaError_t exported = musaIpcGetMemHandle(&ipc, buffer);
    int rc;
    if (exported == musaErrorNotSupported) {
        rc = ioctl(fd, MFLASHKV_SET_HBM, &req);
    } else {
        if (!rt_ok(exported, "musaIpcGetMemHandle")) return false;
        memcpy(h.ipc.gpu_uuid, prop.uuid.bytes, sizeof(h.ipc.gpu_uuid));
        memcpy(h.ipc.ipc_handle, &ipc, sizeof(ipc));
        rc = ioctl(fd, MFLASHKV_LOCAL_SET_HBM, &h);
    }
    if (rc) perror("bind HBM ioctl");
    return rc == 0;
}

int main(int argc, char **argv) {
    const size_t bytes = MFLASHKV_HBM_BYTES;
    void *buffers[MFLASHKV_QPS] = {};
    bool selected[MFLASHKV_QPS] = {}, bound = false, probe = false;
    int gpu = 0, index = 0, fd = -1, export_fd = -1, supported = 0, result = 1;
    unsigned int i, count = 0;
    struct sigaction act;
    struct mflashkv_request req;

    bool verbs = argc > 1 && !strcmp(argv[1], "--verbs");
    if (verbs) {
        ++argv;
        --argc;
    }
    if (argc < 3) {
        fprintf(stderr, "Usage: target_hbm_musa [--verbs] GPU INDEX [QID ...] | target_hbm_musa probe GPU [HCA]\n");
        return 2;
    }
    probe = !strcmp(argv[1], "probe");
    gpu = parse_num(argv[probe ? 2 : 1], 65535);
    if (gpu < 0 || (probe && (verbs || argc > 4))) return 2;
#ifndef MFLASHKV_TARGET_VERBS
    if (verbs || (probe && argc == 4)) {
        fprintf(stderr, "Rebuild target-hbm-musa with TRANSPORT=verbs\n");
        return 2;
    }
#endif
    if (!probe) {
        index = parse_num(argv[2], MFLASHKV_MAX_TARGETS - 1);
        if (index < 0) return 2;
        if (argc > 3) {
            for (int n = 3; n < argc; ++n) {
                int qid = parse_num(argv[n], MFLASHKV_QPS);
                if (qid <= 0 || selected[qid - 1]) return 2;
                selected[qid - 1] = true;
            }
        }
    } else {
        selected[0] = true;
    }

    memset(&act, 0, sizeof(act));
    act.sa_handler = stop_signal;
    sigaction(SIGINT, &act, NULL);
    sigaction(SIGTERM, &act, NULL);

    if (!mu_ok(muInit(0), "muInit") || !rt_ok(musaSetDevice(gpu), "musaSetDevice"))
        return 1;
    if (probe || verbs) {
        char bdf[32];
        if (!rt_ok(musaDeviceGetPCIBusId(bdf, sizeof(bdf), gpu), "musaDeviceGetPCIBusId")) return 1;
        printf("HBM BDF: %s\n", bdf);
    }
    MUdevice dev = 0;
    if (!mu_ok(muDeviceGet(&dev, gpu), "muDeviceGet") ||
        !mu_ok(muDeviceGetAttribute(&supported, MU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev),
               "query DMA_BUF_SUPPORTED"))
        return 1;
    if (!supported) {
        fprintf(stderr, "GPU %d does not support DMA-BUF\n", gpu);
        return 1;
    }

    if (!probe) {
        const char *dev_path = getenv("MFLASHKV_TARGET_DEVICE");
        fd = open(dev_path ? dev_path : "/dev/mflashkv_target", O_RDWR | O_CLOEXEC);
        if (fd < 0) { perror("open target"); return 1; }
        if (argc == 3) {
            memset(&req, 0, sizeof(req));
            req.index = (unsigned)index;
            req.qid = 1;
            if (ioctl(fd, MFLASHKV_QUERY, &req) != 0) {
                perror("query target queues");
                goto cleanup;
            }
            if (!req.initialized_qps || req.initialized_qps > MFLASHKV_QPS) {
                fprintf(stderr, "invalid initialized queue count: %u\n", req.initialized_qps);
                goto cleanup;
            }
            for (i = 0; i < req.initialized_qps; ++i) selected[i] = true;
        }
    }

    for (i = 0; i < MFLASHKV_QPS; ++i) {
        if (!selected[i]) continue;
        if (stopping) goto cleanup;
        struct mflashkv_hbm_request h = { .index = (unsigned)index, .qid = i + 1, .dma_buf_fd = -1, .reserved = 0 };
        unsigned int sync = 1;
        if (!rt_ok(musaMalloc(&buffers[i], bytes), "musaMalloc HBM") ||
            !mu_ok(muPointerSetAttribute(&sync, MU_POINTER_ATTRIBUTE_SYNC_MEMOPS, (MUdeviceptr)buffers[i]),
                   "SYNC_MEMOPS") ||
            !rt_ok(musaMemset(buffers[i], 0, MFLASHKV_QUEUE_BYTES), "zero HBM SQ/CQ") ||
            !rt_ok(musaMemset((char*)buffers[i] + MFLASHKV_QUEUE_BYTES, 0xa5, MFLASHKV_DATA_BYTES), "init HBM slots") ||
            !rt_ok(musaDeviceSynchronize(), "sync HBM init"))
            goto cleanup;

        MUresult ex = muMemGetHandleForAddressRange(&export_fd, (MUdeviceptr)buffers[i], bytes,
            MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, MU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
        if (ex != MUSA_SUCCESS) {
            ex = muMemGetHandleForAddressRange(&export_fd, (MUdeviceptr)buffers[i], bytes,
                MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
        }
        if (!mu_ok(ex, "muMemGetHandleForAddressRange(DMA_BUF_FD)")) goto cleanup;
#ifdef MFLASHKV_TARGET_VERBS
        if (probe && argc == 4 && !probe_mrs(argv[3], export_fd, (uintptr_t)buffers[i])) goto cleanup;
#endif

        if (!probe) {
            h.dma_buf_fd = export_fd;
            if (verbs) {
                if (ioctl(fd, MFLASHKV_SET_HBM, &h) != 0) {
                    perror("MFLASHKV_SET_HBM");
                    goto cleanup;
                }
            } else if (!bind_hbm(fd, gpu, buffers[i], h)) {
                goto cleanup;
            }
            bound = true;
        }
        close(export_fd);
        export_fd = -1;
        ++count;
    }

    printf("HBM READY: gpu=%d index=%d buffers=%u bytes=%zu probe=%d\n",
           gpu, index, count, count * bytes, (int)probe);
    fflush(stdout);
    result = 0;

    while (!probe && !stopping) {
        sleep(1);
        memset(&req, 0, sizeof(req));
        req.index = (unsigned)index;
        for (i = 0; i < MFLASHKV_QPS && !selected[i]; ++i) {}
        req.qid = i + 1;
        if (ioctl(fd, MFLASHKV_QUERY, &req) != 0) {
            if (errno != ENODEV) { perror("query HBM target"); result = 1; }
            break;
        }
    }

cleanup:
    /* Never release the MUSA HBM allocation while SSD DMA could still reference it.
     * Mirror upstream target_hbm.c: keep retrying STOP (with ENODEV meaning already stopped)
     * so mappings and allocations stay alive until the controller is confirmed stopped. */
    if (bound) {
        memset(&req, 0, sizeof(req));
        req.index = (unsigned)index;
        while (ioctl(fd, MFLASHKV_STOP, &req) != 0) {
            if (errno == ENODEV) break;
            perror("HBM stop failed; allocation retained, retrying");
            sleep(1);
        }
    }
    if (fd >= 0) close(fd);
    if (export_fd >= 0) close(export_fd);
    for (i = 0; i < MFLASHKV_QPS; ++i)
        if (buffers[i])
            if (!rt_ok(musaFree(buffers[i]), "musaFree HBM")) result = 1;
    return result;
}
