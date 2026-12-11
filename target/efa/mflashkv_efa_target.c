// SPDX-License-Identifier: MIT
/*
 * Userspace SSD target for the AWS EFA (SRD) transport.
 *
 * Experimental prototype; requires root (a known design problem). Current EC2
 * instances do not allow EFA MRs over NVMe BAR space (an EC2 system design
 * choice), so this target differs from mflashkv_target.ko in two ways:
 *   - it owns the (driver-unbound) NVMe controller from userspace through
 *     sysfs resource0, with queues and 4 KiB slots in hugepages;
 *   - the initiator RDMA-writes one 64-byte command record per request
 *     (the SQE plus its route) into a command ring in DRAM. One relay thread
 *     validates each record and forwards it to the NVMe SQ once both of its
 *     CID copies match the expected CID (SRD may deliver a write's records in
 *     any order), and rings the doorbell. A rejected record stops the
 *     target. The relay also owns the NVMe CQ: for each completion it pushes
 *     the result to the initiator with RDMA write with immediate (read data
 *     straight into the initiator's buffer), then rings the CQ head doorbell.
 *     See include/mflashkv/efa_uapi.h.
 *
 * Usage (root, controller unbound from nvme and not in use):
 *   mflashkv_efa_target BDF SERIAL EFA_DEVICE RUN_DIRECTORY [-q QUEUES] [-d DEPTH] [-c RELAY_CPU]
 * For each QID it writes RUN_DIRECTORY/target.q<QID>.bin (and target.bin for
 * QID 1), then waits for RUN_DIRECTORY/peer.q<QID>.bin (or peer.bin for QID 1)
 * from the initiator. Stop with SIGINT/SIGTERM; the controller is shut down
 * and can be rebound to the nvme driver afterwards. Writes overwrite blocks.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <infiniband/efadv.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <endian.h>
#include <sched.h>
#include <stdatomic.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "mflashkv/efa_uapi.h"

#define SEND_DEPTH 4096 /* upper bound; capped by the device's max_sq_wr */
#define ADMIN_DEPTH 32
#define MAX_QUEUES 64
#define HUGE (2UL << 20)

static void emergency_stop(void);
#define DIE(...)                                                                                             \
    do {                                                                                                     \
        fprintf(stderr, "mflashkv_efa_target: " __VA_ARGS__);                                                \
        fprintf(stderr, "\n");                                                                               \
        emergency_stop();                                                                                    \
        exit(1);                                                                                             \
    } while (0)
#define CHECK(c, ...)                                                                                        \
    do {                                                                                                     \
        if (!(c))                                                                                            \
            DIE(__VA_ARGS__);                                                                                \
    } while (0)

struct sqe {
    uint8_t opc, flags;
    uint16_t cid;
    uint32_t nsid;
    uint64_t rsvd, mptr, prp1, prp2;
    uint32_t cdw10, cdw11, cdw12, cdw13, cdw14, cdw15;
};
struct cqe {
    uint32_t dw0, dw1;
    uint16_t sqhd, sqid, cid, status;
};

_Static_assert(sizeof(struct sqe) == 64 && sizeof(struct mflashkv_efa_command) == 64, "record layout");

struct route {
    uint64_t addr;
    uint32_t key;
    uint16_t slot;
};
struct queue {
    uint32_t qid;
    uint8_t* mem;  /* hugepage: SQ at 0, CQ at 128 KiB, command ring at 256 KiB, ack word at 512 KiB */
    uint8_t* data; /* depth x 4 KiB slots */
    size_t data_bytes;
    struct ibv_mr *cmd_mr, *ack_mr, *data_mr; /* only the command ring and data slots are remote-writable */
    int connected;
    struct ibv_ah* _Atomic ah; /* published by the main thread once the peer file arrives */
    uint32_t peer_qpn, peer_qkey;
    /* relay state */
    uint32_t rung_tail, cq_head, cq_phase, inflight; /* inflight: forwarded, not yet completed */
    uint16_t next_cid;
    struct route* routes; /* copied when forwarded, indexed by SQ position */
    uint8_t* opcodes;
    uint16_t* position; /* CID -> SQ position */
    uint64_t* slot_dma; /* SSD DMA address of each data slot; the relay owns the PRPs */
    uint64_t rings, reorders, pushes, nvme_errors;
};
#define Q_SQ 0
#define Q_CQ (128u << 10)
#define Q_CMD (256u << 10)
#define Q_ACK (512u << 10) /* 4-byte source for write and error completions */

static volatile uint8_t* bar;
static uint64_t bar_phys;
static uint32_t dstrd, depth, nqueues = 1, lba_bytes;
static uint64_t ns_blocks;
static struct queue queues[MAX_QUEUES];
static uint8_t* admin_mem;
static uint32_t atail, ahead, aphase = 1;
static volatile sig_atomic_t stop;
static volatile int relay_run = 1;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}
static uint32_t rd32(uint32_t o) {
    return *(volatile uint32_t*)(bar + o);
}
static uint64_t rd64(uint32_t o) {
    return *(volatile uint64_t*)(bar + o);
}
static void wr32(uint32_t o, uint32_t v) {
    __sync_synchronize();
    *(volatile uint32_t*)(bar + o) = v;
}
static void wr64(uint32_t o, uint64_t v) {
    __sync_synchronize();
    *(volatile uint64_t*)(bar + o) = v;
}
/* On a fatal error, disable the controller before exiting: a reset aborts in-flight commands, so the SSD
   stops DMA into the hugepages that exit() releases. */
static void emergency_stop(void) {
    static atomic_flag once = ATOMIC_FLAG_INIT;
    if (!bar || atomic_flag_test_and_set(&once))
        return;
    wr32(0x14, rd32(0x14) & ~1u);
    const uint64_t t0 = now_ns();
    while ((rd32(0x1c) & 1) && now_ns() - t0 < 30000000000ull)
        usleep(1000);
}
static uint32_t db(uint32_t qid, int cq) {
    return 0x1000 + (2 * qid + cq) * (4u << dstrd);
}

static void* huge_alloc(size_t bytes) {
    bytes = (bytes + HUGE - 1) & ~(HUGE - 1);
    void* p = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE | MAP_LOCKED, -1, 0);
    CHECK(p != MAP_FAILED, "hugepage allocation of %zu bytes failed (%s); reserve 2 MiB hugepages", bytes,
          strerror(errno));
    memset(p, 0, bytes);
    return p;
}
/* No guest IOMMU is assumed: the DMA address is the physical address. */
static uint64_t dma_addr(const void* v) {
    static int fd = -1;
    uint64_t e;
    if (fd < 0)
        fd = open("/proc/self/pagemap", O_RDONLY);
    CHECK(fd >= 0 && pread(fd, &e, 8, ((uintptr_t)v / 4096) * 8) == 8, "pagemap");
    CHECK((e & (1ull << 63)) && (e & ((1ull << 55) - 1)), "page not present or PFN hidden (need root)");
    return (e & ((1ull << 55) - 1)) * 4096 + ((uintptr_t)v & 4095);
}

static void wait_ready(int want) {
    const uint64_t timeout = ((rd64(0) >> 24) & 0xff) * 500000000ull + 1000000000ull, t0 = now_ns();
    while ((rd32(0x1c) & 1) != (uint32_t)want) {
        CHECK(!(rd32(0x1c) & 2), "controller fatal status");
        CHECK(now_ns() - t0 < timeout, "CSTS.RDY timeout");
        usleep(1000);
    }
}
static struct cqe admin(struct sqe s) {
    struct sqe* asq = (struct sqe*)admin_mem;
    volatile struct cqe* acq = (volatile struct cqe*)(admin_mem + 4096);
    s.cid = (uint16_t)atail;
    asq[atail] = s;
    atail = (atail + 1) % ADMIN_DEPTH;
    wr32(db(0, 0), atail);
    const uint64_t t0 = now_ns();
    while ((acq[ahead].status & 1) != aphase)
        CHECK(now_ns() - t0 < 10000000000ull, "admin opcode %#x timeout", s.opc);
    struct cqe c = *(struct cqe*)&acq[ahead];
    if (++ahead == ADMIN_DEPTH) {
        ahead = 0;
        aphase ^= 1;
    }
    wr32(db(0, 1), ahead);
    CHECK(!(c.status >> 1), "admin opcode %#x failed, status %#x", s.opc, c.status >> 1);
    return c;
}

static void sysfs_read(const char* bdf, const char* leaf, char* buf, size_t n) {
    char path[256];
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/%s", bdf, leaf);
    FILE* f = fopen(path, "r");
    CHECK(f && fgets(buf, (int)n, f), "read %s", path);
    fclose(f);
}

static void controller_open(const char* bdf, const char* serial) {
    char path[256], buf[128];
    struct stat st;
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/driver", bdf);
    CHECK(lstat(path, &st) != 0, "%s is bound to a driver; unbind it first (it must be offline)", bdf);
    /* Enable memory decoding and bus mastering. */
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/config", bdf);
    int cfg = open(path, O_RDWR);
    uint16_t cmd;
    CHECK(cfg >= 0 && pread(cfg, &cmd, 2, 4) == 2, "read PCI command register");
    cmd |= 0x6;
    CHECK(pwrite(cfg, &cmd, 2, 4) == 2, "write PCI command register");
    close(cfg);
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/resource0", bdf);
    int fd = open(path, O_RDWR | O_SYNC);
    CHECK(fd >= 0, "open %s: %s", path, strerror(errno));
    bar = mmap(NULL, 0x4000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(bar != MAP_FAILED, "map BAR0");
    sysfs_read(bdf, "resource", buf, sizeof buf);
    bar_phys = strtoull(buf, NULL, 16);

    const uint64_t cap = rd64(0);
    const uint32_t mqes = (uint32_t)(cap & 0xffff) + 1;
    dstrd = (cap >> 32) & 0xf;
    CHECK(((cap >> 48) & 0xf) == 0, "controller does not support 4 KiB pages");
    if (depth > mqes) {
        fprintf(stderr, "queue depth %u exceeds the controller limit (MQES %u); using %u\n", depth, mqes,
                mqes);
        depth = mqes;
    }
    while (depth & (depth - 1))
        depth &= depth - 1;
    CHECK(depth >= 128 && depth <= MFLASHKV_DEPTH, "queue depth %u unsupported (MQES %u)", depth, mqes);

    admin_mem = huge_alloc(HUGE);
    if (rd32(0x14) & 1) {
        wr32(0x14, rd32(0x14) & ~1u);
        wait_ready(0);
    }
    wr32(0x24, (ADMIN_DEPTH - 1) | ((ADMIN_DEPTH - 1) << 16));
    wr64(0x28, dma_addr(admin_mem));
    wr64(0x30, dma_addr(admin_mem + 4096));
    wr32(0x14, (6u << 16) | (4u << 20) | 1);
    wait_ready(1);

    uint8_t* id = admin_mem + 8192;
    struct sqe s = {0};
    s.opc = 0x06;
    s.prp1 = dma_addr(id);
    s.cdw10 = 1;
    admin(s);
    char sn[21] = {0};
    memcpy(sn, id + 4, 20);
    for (int i = 19; i >= 0 && sn[i] == ' '; --i)
        sn[i] = 0;
    CHECK(!strcmp(sn, serial), "serial mismatch: controller reports '%s'", sn);
    memset(id, 0, 4096);
    s = (struct sqe){0};
    s.opc = 0x06;
    s.nsid = 1;
    s.prp1 = dma_addr(id);
    admin(s);
    ns_blocks = *(uint64_t*)id;
    const uint32_t flbas = (id[26] & 0xf) | ((id[26] >> 1) & 0x30), lbaf = *(uint32_t*)(id + 128 + 4 * flbas);
    lba_bytes = 1u << ((lbaf >> 16) & 0xff);
    CHECK(lba_bytes >= 512 && lba_bytes <= 4096, "LBA size %u unsupported", lba_bytes);
    CHECK(!(lbaf & 0xffff), "namespaces with metadata are unsupported");
    s = (struct sqe){0};
    s.opc = 0x09;
    s.cdw10 = 0x07;
    s.cdw11 = (nqueues - 1) | ((nqueues - 1) << 16);
    const struct cqe granted = admin(s);
    CHECK((granted.dw0 & 0xffff) + 1 >= nqueues && (granted.dw0 >> 16) + 1 >= nqueues,
          "controller granted fewer than %u queues", nqueues);
    printf("controller %s serial %s: ns1 %lu x %u B, depth %u, %u queue(s)\n", bdf, sn,
           (unsigned long)ns_blocks, lba_bytes, depth, nqueues);
}

static void queue_pair(struct queue* q, int create) {
    struct sqe s = {0};
    if (!create) {
        s.opc = 0x00; /* delete SQ, then CQ */
        s.cdw10 = q->qid;
        admin(s);
        s.opc = 0x04;
        admin(s);
        return;
    }
    /* CIDs advance modulo 65535, so 0xffff marks an entry the initiator has
     * not written yet (a zeroed entry would match the first CID, 0). */
    memset(q->mem, 0, HUGE);
    for (uint32_t p = 0; p < depth; ++p) {
        struct mflashkv_efa_command* c = (struct mflashkv_efa_command*)(q->mem + Q_CMD) + p;
        c->cid = c->cid_check = 0xffff;
    }
    s.opc = 0x05; /* create I/O CQ, physically contiguous, no interrupts */
    s.prp1 = dma_addr(q->mem + Q_CQ);
    s.cdw10 = ((depth - 1) << 16) | q->qid;
    s.cdw11 = 1;
    admin(s);
    s = (struct sqe){0};
    s.opc = 0x01; /* create I/O SQ */
    s.prp1 = dma_addr(q->mem + Q_SQ);
    s.cdw10 = ((depth - 1) << 16) | q->qid;
    s.cdw11 = (q->qid << 16) | 1;
    admin(s);
}

/* Reads block 0 through the queue until the controller accepts I/O (a freshly
 * enabled EC2 instance-store controller can briefly fail reads), then
 * recreates the queue pair so the initiator starts at position 0. */
static void queue_warm(struct queue* q) {
    volatile struct cqe* cq = (volatile struct cqe*)(q->mem + Q_CQ);
    struct sqe* sq = (struct sqe*)(q->mem + Q_SQ);
    const uint64_t t0 = now_ns();
    for (uint32_t pos = 0;; ++pos) {
        CHECK(pos < depth - 1, "QID %u: I/O probe kept failing", q->qid);
        struct sqe s = {0};
        s.opc = 0x02;
        s.cid = (uint16_t)pos;
        s.nsid = 1;
        s.prp1 = dma_addr(q->data);
        s.cdw12 = 4096 / lba_bytes - 1;
        sq[pos] = s;
        wr32(db(q->qid, 0), pos + 1);
        while ((cq[pos].status & 1) != 1)
            CHECK(now_ns() - t0 < 10000000000ull, "QID %u: I/O probe timeout", q->qid);
        wr32(db(q->qid, 1), pos + 1);
        if (!(cq[pos].status >> 1))
            break;
        usleep(100000);
    }
    queue_pair(q, 0);
    queue_pair(q, 1);
}

static void queues_create(void) {
    for (uint32_t i = 0; i < nqueues; ++i) {
        struct queue* q = &queues[i];
        q->qid = i + 1;
        q->mem = huge_alloc(HUGE);
        q->data_bytes = (size_t)depth * 4096;
        q->data = huge_alloc(q->data_bytes);
        queue_pair(q, 1);
        queue_warm(q);
    }
}

static void controller_close(void) {
    for (uint32_t i = 0; i < nqueues; ++i)
        queue_pair(&queues[i], 0);
    wr32(0x14, (rd32(0x14) & ~(3u << 14)) | (1u << 14));
    const uint64_t t0 = now_ns();
    while (((rd32(0x1c) >> 2) & 3) != 2 && now_ns() - t0 < 10000000000ull)
        usleep(1000);
    wr32(0x14, 0);
    wait_ready(0);
}

struct efa {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_qp_ex* qpx;
    union ibv_gid gid;
    uint32_t outstanding, send_depth;
    uint32_t qkey; /* random, published in every endpoint */
    uint64_t send_errors;
};
static struct efa nic;

static void reap(struct efa* e, uint32_t keep) {
    struct ibv_wc wc[64];
    do {
        const int n = ibv_poll_cq(e->cq, 64, wc);
        CHECK(n >= 0, "poll send CQ");
        for (int i = 0; i < n; ++i)
            if (wc[i].status != IBV_WC_SUCCESS && !e->send_errors++)
                fprintf(stderr, "push failed: %s (vendor %#x)\n", ibv_wc_status_str(wc[i].status),
                        wc[i].vendor_err);
        e->outstanding -= (uint32_t)n;
    } while (e->outstanding > keep);
}

/* Forwards the command records the initiator has published, in order. */
static void relay_sq(struct queue* q) {
    volatile struct mflashkv_efa_command* ring = (volatile struct mflashkv_efa_command*)(q->mem + Q_CMD);
    struct sqe* sq = (struct sqe*)(q->mem + Q_SQ);
    uint32_t n = 0;
    /* At most depth - 1 commands in the SQ: a peer that publishes records ahead cannot overrun it. */
    for (; q->inflight + n < depth - 1; ++n) {
        const uint32_t p = (q->rung_tail + n) % depth;
        const uint16_t cid = (uint16_t)((q->next_cid + n) % 65535u);
        if (ring[p].cid != cid)
            break;
        atomic_thread_fence(memory_order_acquire);
        struct mflashkv_efa_command c;
        memcpy(&c, (const void*)&ring[p], sizeof c);
        if (c.cid != cid || c.cid_check != cid) {
            ++q->reorders; /* record still landing */
            break;
        }
        CHECK(c.slot < depth && (c.opcode == 0x01 || c.opcode == 0x02), "QID %u: bad command record", q->qid);
        /* Never trust initiator-supplied DMA addresses or ranges: one 4 KiB block of namespace 1,
           PRP data transfer, no fused operation, only the FUA control bit. */
        {
            const uint64_t slba = (uint64_t)c.cdw10 | ((uint64_t)c.cdw11 << 32);
            const uint32_t lbas = 4096 / lba_bytes;
            CHECK(c.nsid == 1 && c.flags == 0 && (c.cdw12 & 0xffff) == lbas - 1 &&
                      !(c.cdw12 & ~0x4000ffffu) && slba % lbas == 0 && slba < ns_blocks &&
                      ns_blocks - slba >= lbas,
                  "QID %u: rejected command (nsid %u flags %#x cdw12 %#x slba %lu)", q->qid, c.nsid, c.flags,
                  c.cdw12, (unsigned long)slba);
            c.prp1 = q->slot_dma[c.slot];
            c.prp2 = 0;
        }
        q->routes[p] = (struct route){c.route_addr, c.route_key, (uint16_t)c.slot};
        q->opcodes[p] = c.opcode;
        q->position[cid] = (uint16_t)p;
        c.route_addr = 0;
        c.route_key = c.slot = 0;
        c.cid_check = 0;
        memcpy(&sq[p], &c, sizeof c);
    }
    if (!n)
        return;
    q->inflight += n;
    q->rung_tail = (q->rung_tail + n) % depth;
    q->next_cid = (uint16_t)((q->next_cid + n) % 65535u);
    wr32(db(q->qid, 0), q->rung_tail);
    ++q->rings;
}

/* Pushes every new NVMe completion to its route, then frees the CQ entries. */
static void relay_cq(struct efa* e, struct queue* q) {
    struct ibv_ah* ah = atomic_load_explicit(&q->ah, memory_order_acquire);
    if (!ah)
        return;
    const volatile struct cqe* cq = (const volatile struct cqe*)(q->mem + Q_CQ);
    uint32_t n = 0;
    while ((cq[q->cq_head].status & 1) == q->cq_phase) {
        if (!n) {
            if (e->outstanding + depth > e->send_depth)
                reap(e, e->send_depth - depth);
            ibv_wr_start(e->qpx);
        }
        atomic_thread_fence(memory_order_acquire);
        const uint16_t cid = cq[q->cq_head].cid, status = (uint16_t)(cq[q->cq_head].status >> 1);
        const uint32_t p = q->position[cid];
        const struct route* r = &q->routes[p];
        const int data = q->opcodes[p] == 0x02 && !status;
        e->qpx->wr_id = 0;
        e->qpx->wr_flags = IBV_SEND_SIGNALED;
        ibv_wr_rdma_write_imm(e->qpx, r->key, r->addr, htobe32((uint32_t)cid | (uint32_t)status << 16));
        if (data)
            ibv_wr_set_sge(e->qpx, q->data_mr->lkey, (uintptr_t)(q->data + (size_t)r->slot * 4096), 4096);
        else
            ibv_wr_set_sge(e->qpx, q->ack_mr->lkey, (uintptr_t)(q->mem + Q_ACK), 4);
        ibv_wr_set_ud_addr(e->qpx, ah, q->peer_qpn, q->peer_qkey);
        ++n;
        q->nvme_errors += status != 0;
        if (++q->cq_head == depth) {
            q->cq_head = 0;
            q->cq_phase ^= 1;
        }
    }
    if (!n)
        return;
    CHECK(!ibv_wr_complete(e->qpx), "post push: %s", strerror(errno));
    e->outstanding += n;
    q->inflight -= n;
    q->pushes += n;
    wr32(db(q->qid, 1), q->cq_head);
}

static void* relay(void* arg) {
    const int cpu = *(int*)arg;
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    while (relay_run) {
        for (uint32_t i = 0; i < nqueues; ++i) {
            relay_sq(&queues[i]);
            relay_cq(&nic, &queues[i]);
        }
        if (nic.outstanding)
            reap(&nic, UINT32_MAX);
    }
    return NULL;
}

static void efa_open(struct efa* e, const char* name) {
    int n;
    struct ibv_device** list = ibv_get_device_list(&n);
    for (int i = 0; i < n && !e->ctx; i++)
        if (!strcmp(ibv_get_device_name(list[i]), name))
            e->ctx = ibv_open_device(list[i]);
    ibv_free_device_list(list);
    CHECK(e->ctx, "EFA device %s not found", name);
    struct efadv_device_attr attr = {0};
    CHECK(!efadv_query_device(e->ctx, &attr, sizeof attr) &&
              (attr.device_caps & EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE) &&
              (attr.device_caps & EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV),
          "%s lacks RDMA write or unsolicited write receive", name);
    /* p5en EFA allows 4096 send WRs per QP, p6-b200 2048. One relay round posts at most depth WRs. */
    e->send_depth = attr.max_sq_wr < SEND_DEPTH ? attr.max_sq_wr : SEND_DEPTH;
    CHECK(e->send_depth >= depth, "%s send queue (%u) smaller than queue depth %u", name, e->send_depth,
          depth);
    e->pd = ibv_alloc_pd(e->ctx);
    e->cq = ibv_create_cq(e->ctx, e->send_depth, NULL, NULL, 0);
    CHECK(e->pd && e->cq, "PD/CQ");
    struct ibv_qp_init_attr_ex a = {0};
    a.qp_type = IBV_QPT_DRIVER;
    a.send_cq = a.recv_cq = e->cq;
    a.cap.max_send_wr = e->send_depth;
    a.cap.max_recv_wr = 1;
    a.cap.max_send_sge = 1;
    a.cap.max_recv_sge = 1;
    a.pd = e->pd;
    a.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
    a.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM;
    struct efadv_qp_init_attr ea = {0};
    ea.driver_qp_type = EFADV_QP_DRIVER_TYPE_SRD;
    /* Both ends must agree, otherwise pushes fail with FEATURE_MISMATCH. */
    ea.flags = EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV;
    e->qp = efadv_create_qp_ex(e->ctx, &a, &ea, sizeof ea);
    CHECK(e->qp, "create SRD QP: %s", strerror(errno));
    e->qpx = ibv_qp_to_qp_ex(e->qp);
    struct ibv_qp_attr qa = {0};
    qa.qp_state = IBV_QPS_INIT;
    qa.port_num = 1;
    /* Nonzero with bit 31 clear: QKEYs with the high bit set are reserved for privileged use. */
    while (!e->qkey) {
        CHECK(getrandom(&e->qkey, sizeof e->qkey, 0) == (ssize_t)sizeof e->qkey, "getrandom");
        e->qkey &= 0x7fffffffu;
    }
    qa.qkey = e->qkey;
    CHECK(!ibv_modify_qp(e->qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY), "INIT");
    memset(&qa, 0, sizeof qa);
    qa.qp_state = IBV_QPS_RTR;
    CHECK(!ibv_modify_qp(e->qp, &qa, IBV_QP_STATE), "RTR");
    memset(&qa, 0, sizeof qa);
    qa.qp_state = IBV_QPS_RTS;
    CHECK(!ibv_modify_qp(e->qp, &qa, IBV_QP_STATE | IBV_QP_SQ_PSN), "RTS");
    CHECK(!ibv_query_gid(e->ctx, 1, 0, &e->gid), "GID");
}

static void write_private(const char* path, const void* p, size_t n) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0 && write(fd, p, n) == (ssize_t)n && !close(fd), "write %s", path);
}

static void export_endpoint(struct efa* e, struct queue* q, const char* dir) {
    /* The peer may write only the command ring and the data slots; the SQ and CQ stay private. */
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    q->cmd_mr = ibv_reg_mr(e->pd, q->mem + Q_CMD, (size_t)depth * 64, access);
    q->ack_mr = ibv_reg_mr(e->pd, q->mem + Q_ACK, 4096, IBV_ACCESS_LOCAL_WRITE);
    q->data_mr = ibv_reg_mr(e->pd, q->data, q->data_bytes, access);
    CHECK(q->cmd_mr && q->ack_mr && q->data_mr, "register queue memory: %s", strerror(errno));
    q->routes = calloc(depth, sizeof *q->routes);
    q->opcodes = calloc(depth, 1);
    q->position = calloc(65536, sizeof *q->position);
    CHECK(q->routes && q->opcodes && q->position, "allocation");
    q->cq_phase = 1;
    struct mflashkv_efa_endpoint* ep = calloc(1, sizeof *ep);
    CHECK(ep, "allocation");
    ep->abi = MFLASHKV_EFA_ABI;
    ep->qpn = e->qp->qp_num;
    ep->qkey = e->qkey;
    memcpy(ep->gid, e->gid.raw, 16);
    ep->cmd = (struct mflashkv_region){(uintptr_t)(q->mem + Q_CMD), q->cmd_mr->rkey, depth * 64};
    ep->data = (struct mflashkv_region){(uintptr_t)q->data, q->data_mr->rkey, depth * 4096};
    q->slot_dma = calloc(depth, sizeof *q->slot_dma);
    CHECK(q->slot_dma, "allocation");
    for (uint32_t i = 0; i < depth; ++i)
        ep->data_dma[i] = q->slot_dma[i] = dma_addr(q->data + (size_t)i * 4096);
    ep->ns_blocks = ns_blocks;
    ep->lba_bytes = lba_bytes;
    ep->qid = q->qid;
    ep->depth = depth;
    ep->nsid = 1;
    char path[512];
    snprintf(path, sizeof path, "%s/target.q%u.bin", dir, q->qid);
    write_private(path, ep, sizeof *ep);
    if (q->qid == 1) {
        snprintf(path, sizeof path, "%s/target.bin", dir);
        write_private(path, ep, sizeof *ep);
    }
    free(ep);
}

/* An SRD responder must hold an address handle for each requester; the relay
 * also uses it to push completions. */
static int try_connect(struct efa* e, struct queue* q, const char* dir) {
    char path[512];
    snprintf(path, sizeof path, "%s/peer.q%u.bin", dir, q->qid);
    FILE* f = fopen(path, "rb");
    if (!f && q->qid == 1) {
        snprintf(path, sizeof path, "%s/peer.bin", dir);
        f = fopen(path, "rb");
    }
    if (!f)
        return 0;
    struct mflashkv_efa_endpoint* peer = calloc(1, sizeof *peer);
    CHECK(peer, "allocation");
    const size_t got = fread(peer, 1, sizeof *peer, f);
    fclose(f);
    if (got != sizeof *peer) {
        free(peer);
        return 0; /* still being written */
    }
    if (peer->abi != MFLASHKV_EFA_ABI || peer->qid != q->qid || !peer->qkey || (peer->qkey >> 31)) {
        fprintf(stderr, "ignoring %s: wrong ABI, QID or QKEY\n", path);
        free(peer);
        return 0;
    }
    struct ibv_ah_attr attr = {0};
    attr.is_global = 1;
    attr.port_num = 1;
    memcpy(attr.grh.dgid.raw, peer->gid, 16);
    struct ibv_ah* ah = ibv_create_ah(e->pd, &attr);
    CHECK(ah, "address handle for peer of QID %u", q->qid);
    q->peer_qpn = peer->qpn;
    q->peer_qkey = peer->qkey;
    atomic_store_explicit(&q->ah, ah, memory_order_release);
    printf("QID %u: peer QPN %u connected\n", q->qid, peer->qpn);
    free(peer);
    return 1;
}

static void on_signal(int sig) {
    (void)sig;
    stop = 1;
}

int main(int argc, char** argv) {
    int relay_cpu = -1, opt;
    depth = 2048;
    while ((opt = getopt(argc, argv, "q:d:c:")) != -1) {
        if (opt == 'q')
            nqueues = (uint32_t)atoi(optarg);
        else if (opt == 'd')
            depth = (uint32_t)atoi(optarg);
        else if (opt == 'c')
            relay_cpu = atoi(optarg);
        else
            DIE("usage");
    }
    if (argc - optind != 4) {
        fprintf(stderr,
                "Usage: %s BDF SERIAL EFA_DEVICE RUN_DIRECTORY [-q QUEUES] [-d DEPTH] [-c RELAY_CPU]\n",
                argv[0]);
        return 2;
    }
    const char *bdf = argv[optind], *serial = argv[optind + 1], *dev = argv[optind + 2],
               *dir = argv[optind + 3];
    CHECK(nqueues >= 1 && nqueues <= MAX_QUEUES, "QUEUES must be 1..%d", MAX_QUEUES);
    CHECK(sysconf(_SC_PAGESIZE) == 4096, "page size must be 4096");
    setvbuf(stdout, NULL, _IOLBF, 0);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    controller_open(bdf, serial);
    queues_create();
    struct efa* e = &nic;
    efa_open(e, dev);
    for (uint32_t i = 0; i < nqueues; ++i)
        export_endpoint(e, &queues[i], dir);
    printf("exported %u endpoint(s) to %s via %s (QPN %u); waiting for peer files\n", nqueues, dir, dev,
           e->qp->qp_num);

    pthread_t thread;
    CHECK(!pthread_create(&thread, NULL, relay, &relay_cpu), "relay thread");
    while (!stop) {
        for (uint32_t i = 0; i < nqueues; ++i)
            if (!queues[i].connected)
                queues[i].connected = try_connect(e, &queues[i], dir);
        usleep(100000);
    }
    relay_run = 0;
    pthread_join(thread, NULL);
    for (uint32_t i = 0; i < nqueues; ++i)
        printf("QID %u: %lu SQ doorbells, %lu polls saw a record still landing (SRD), %lu pushes, "
               "%lu NVMe errors, %lu push failures\n",
               queues[i].qid, (unsigned long)queues[i].rings, (unsigned long)queues[i].reorders,
               (unsigned long)queues[i].pushes, (unsigned long)queues[i].nvme_errors,
               (unsigned long)nic.send_errors);
    ibv_destroy_qp(e->qp);
    for (uint32_t i = 0; i < nqueues; ++i) {
        ibv_dereg_mr(queues[i].cmd_mr);
        ibv_dereg_mr(queues[i].ack_mr);
        ibv_dereg_mr(queues[i].data_mr);
    }
    controller_close();
    printf("controller shut down; rebind with: echo %s > /sys/bus/pci/drivers/nvme/bind\n", bdf);
    return 0;
}
