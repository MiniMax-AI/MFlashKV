#include "files.hpp"
#include "mflashkv/nvme.hpp"
#include "mflashkv/target_uapi.h"
#include <array>
#include <infiniband/verbs.h>

using namespace sample;
namespace nv = mflashkv::nvme;
namespace {
constexpr unsigned depth = 256;
struct alignas(4096) Ram {
    nv::Command sq[depth];
    nv::Completion cq[depth];
    alignas(4096) uint8_t slots[depth][4096];
    uint32_t tail, head;
};
// Only the test peer emulates an SSD. It neither posts initiator work nor
// copies into GPU memory. Serve exactly a write and read to scratch block 7.
int run(const std::string& dir, const char* hca, int gid_index, const char* oracle, bool graph) {
    static Ram ram{};
    std::array<uint8_t, 4096> expected{}, media{};
    read_file(oracle, expected.data(), expected.size());
    auto** list = ibv_get_device_list(nullptr);
    ibv_context* ctx = nullptr;
    for (int i = 0; list && list[i]; ++i)
        if (!strcmp(ibv_get_device_name(list[i]), hca))
            ctx = ibv_open_device(list[i]);
    if (list)
        ibv_free_device_list(list);
    if (!ctx)
        return 1;
    ibv_port_attr port{};
    ibv_gid gid{};
    check(ibv_query_port(ctx, 1, &port), "port");
    check(ibv_query_gid(ctx, 1, gid_index, &gid), "gid");
    auto* pd = ibv_alloc_pd(ctx);
    auto* cq = ibv_create_cq(ctx, 16, nullptr, nullptr, 0);
    if (!pd || !cq)
        return 1;
    auto* mr = ibv_reg_mr(pd, &ram, sizeof(ram),
                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    ibv_qp_init_attr init{};
    init.qp_type = IBV_QPT_RC;
    init.send_cq = init.recv_cq = cq;
    init.cap = {16, 1, 1, 1, 0};
    auto* qp = ibv_create_qp(pd, &init);
    if (!qp || !mr)
        return 1;
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT;
    a.port_num = 1;
    a.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    check(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS),
          "init");
    mflashkv_endpoint e{};
    e.abi = MFLASHKV_ABI;
    e.qpn = qp->qp_num;
    e.qid = e.nsid = 1;
    e.depth = e.buffer_slots = depth;
    e.lba_bytes = 4096;
    e.ns_blocks = graph ? 257 : 16;
    e.path_mtu = 128u << port.active_mtu;
    memcpy(e.gid, gid.raw, 16);
    auto region = [&](void* ptr, unsigned bytes) { return mflashkv_region{uintptr_t(ptr), mr->rkey, bytes}; };
    e.sq = region(ram.sq, sizeof(ram.sq));
    e.cq = region(ram.cq, sizeof(ram.cq));
    e.data = region(ram.slots, sizeof(ram.slots));
    e.sqdb = region(&ram.tail, 4);
    e.cqdb = region(&ram.head, 4);
    for (unsigned i = 0; i < depth; ++i)
        e.data_dma[i] = 0x100000u + 4096 * i;
    publish(dir + "/target.bin", &e, sizeof(e));
    await(dir + "/peer.bin");
    mflashkv_endpoint peer{};
    read_file(dir + "/peer.bin", &peer, sizeof(peer));
    if (peer.abi != MFLASHKV_ABI || peer.qid != 1 || !mflashkv_valid_path_mtu(peer.path_mtu) ||
        peer.path_mtu > e.path_mtu)
        return 1;
    a.qp_state = IBV_QPS_RTR;
    a.dest_qp_num = peer.qpn;
    a.path_mtu = ibv_mtu(__builtin_ctz(peer.path_mtu) - 7);
    a.max_dest_rd_atomic = 16;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    a.ah_attr.port_num = 1;
    a.ah_attr.grh.hop_limit = 64;
    a.ah_attr.grh.sgid_index = gid_index;
    memcpy(a.ah_attr.grh.dgid.raw, peer.gid, 16);
    check(ibv_modify_qp(qp, &a,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
          "RTR");
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;
    a.retry_cnt = a.rnr_retry = 3;
    a.max_rd_atomic = 16;
    check(ibv_modify_qp(qp, &a,
                        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                            IBV_QP_MAX_QP_RD_ATOMIC),
          "RTS");
    publish(dir + "/connected", "", 0);
    auto await_db = [](uint32_t* db, unsigned value, const char* name) {
        auto end = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (__atomic_load_n(db, __ATOMIC_ACQUIRE) != value)
            if (std::chrono::steady_clock::now() > end)
                throw std::runtime_error(std::string(name) + " timeout, expected " + std::to_string(value));
    };
    if (graph) {
        unsigned position = 0;
        for (unsigned count : {1u, 255u, 256u, 257u}) {
            for (unsigned first = 0; first < count;) {
                unsigned wave = nv::wave_size(count - first, depth);
                unsigned tail = (position + wave) % depth;
                await_db(&ram.tail, tail, "SQ doorbell");
                for (unsigned k = 0; k < wave; ++k) {
                    unsigned slot = wave - 1 - k;
                    auto cmd = ram.sq[(position + slot) % depth];
                    if (cmd.opcode != nv::kRead || cmd.cid != (position + slot) % 65535 ||
                        cmd.slba != first + slot || cmd.prp1 != e.data_dma[slot])
                        throw std::runtime_error("invalid graph SQE");
                    for (unsigned j = 0; j < 4096; ++j)
                        ram.slots[slot][j] = uint8_t(expected[j] ^ (cmd.slba >> (8 * (j & 1))));
                    auto& result = ram.cq[(position + k) % depth];
                    result.sq_head = tail;
                    result.sq_id = 1;
                    result.cid = cmd.cid;
                    __atomic_store_n(&result.status, uint16_t(1 ^ (((position + k) / depth) & 1)),
                                     __ATOMIC_RELEASE);
                }
                await_db(&ram.head, tail, "CQ doorbell");
                first += wave;
                position += wave;
            }
        }
    } else
        for (unsigned i = 0; i < 2; ++i) {
            await_db(&ram.tail, i + 1, "SQ doorbell");
            auto cmd = ram.sq[i];
            if (cmd.opcode != (i ? nv::kRead : nv::kWrite) || cmd.slba != 7 || cmd.nsid != 1 ||
                cmd.cid != i || cmd.prp1 != e.data_dma[0] || cmd.nlb ||
                cmd.control != (i ? 0 : nv::kForceUnitAccess))
                throw std::runtime_error("malformed SQE at SQ doorbell");
            if (!i) {
                memcpy(media.data(), ram.slots[0], 4096);
                if (media != expected)
                    throw std::runtime_error("wrong write payload at SQ doorbell");
                memset(ram.slots[0], 0, 4096);
            } else
                memcpy(ram.slots[0], media.data(), 4096);
            ram.cq[i].sq_head = i + 1;
            ram.cq[i].sq_id = 1;
            ram.cq[i].cid = i;
            __atomic_store_n(&ram.cq[i].status, uint16_t(1), __ATOMIC_RELEASE);
            await_db(&ram.head, i + 1, "CQ doorbell");
        }
    check(ibv_destroy_qp(qp), "destroy QP");
    check(ibv_dereg_mr(mr), "deregister");
    check(ibv_destroy_cq(cq), "destroy CQ");
    check(ibv_dealloc_pd(pd), "dealloc PD");
    return ibv_close_device(ctx);
}
} // namespace
int main(int argc, char** argv) {
    bool graph = argc == 6 && !strcmp(argv[5], "--graph");
    if (argc != 5 && !graph) {
        fprintf(stderr, "Usage: ram_target RUN_DIR HCA GID_INDEX EXPECTED_4096B [--graph]\n");
        return 2;
    }
    try {
        auto gid = number(argv[3]);
        return gid > 255 ? 2 : run(argv[1], argv[2], gid, argv[4], graph);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
