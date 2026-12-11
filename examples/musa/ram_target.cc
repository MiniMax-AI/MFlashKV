#include "files.hpp"
#include "mflashkv/nvme.hpp"
#include "mflashkv/target_uapi.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <thread>
#include <utility>
#include <infiniband/verbs.h>
#include <vector>

using namespace sample;
namespace nv = mflashkv::nvme;
namespace {
constexpr unsigned depth = 256;
#ifndef MFLASHKV_MUSA_DEPTH
#define MFLASHKV_MUSA_DEPTH 2048
#endif
constexpr unsigned ram_depth = MFLASHKV_MUSA_DEPTH;
struct alignas(4096) Ram {
    nv::Command sq[ram_depth];
    nv::Completion cq[ram_depth];
    alignas(4096) uint8_t slots[ram_depth][4096];
    uint32_t tail, head;
};
// Script mode receives the CQ-head acknowledgement through its own key so that
// a test can revoke the key and fail that acknowledgement.
uint32_t ack;

// Only the test peer emulates an SSD. It neither posts initiator work nor
// copies into GPU memory. Serve exactly a write and read to scratch block 7.
// Script mode: each plan line is KIND[fl] COUNT [FAULT]. `pre` variants publish
// completions before the SQ doorbell, `live` variants after it, `partial` in two
// halves 300 ms apart, `nvme`/`qid`/`dupcid` fault request FAULT, `ackfail`
// and `mwackfail` revoke the acknowledgement key, `stop` exits without
// completions. A `w` prefix writes and an `f` suffix selects Fused on the
// initiator. A write is always served like `live`, whatever its kind says.
int script(Ram& ram, const std::string& dir, const mflashkv_endpoint& e, ibv_mr* ack_mr, const char* oracle,
           unsigned script_depth) {
    std::array<uint8_t, 32 * 4096> pages{};
    read_file(oracle, pages.data(), pages.size());
    await(dir + "/plan");
    std::ifstream in(dir + "/plan");
    std::string line;
    // RAM_SKIP=n drops the first n plan lines, so that a run which starts at a later configuration
    // still meets this peer at request zero.
    if (const char* skip = std::getenv("RAM_SKIP"))
        for (unsigned n = unsigned(std::atoi(skip)); n-- && std::getline(in, line);) {
        }
    unsigned position = 0;
    const uint32_t* ackp = reinterpret_cast<const uint32_t*>(e.cqdb.addr);
    std::array<std::pair<unsigned, unsigned>, 8> seen{}; // recent acknowledgements: position, value
    size_t seen_i = 0;
    // Largest gap between two consecutive lines: this thread not being scheduled.
    std::chrono::steady_clock::time_point last_line, gap_at;
    long long gap_us = -1; // the first line has no predecessor
    auto await_db = [&](const uint32_t* db, unsigned value, const char* name) {
        const auto now0 = std::chrono::steady_clock::now();
        if (gap_us >= 0) {
            const long long since = std::chrono::duration_cast<std::chrono::microseconds>(now0 - last_line).count();
            if (since > gap_us)
                gap_us = since, gap_at = last_line;
        } else {
            gap_us = 0;
            gap_at = now0;
        }
        last_line = now0;
        auto end = now0 + std::chrono::seconds(15);
        while (__atomic_load_n(db, __ATOMIC_ACQUIRE) != value)
            if (std::chrono::steady_clock::now() > end) {
                std::string history = " acknowledgements";
                for (size_t t = 0; t < seen.size(); ++t) {
                    const auto [at, ack] = seen[(seen_i + t) % seen.size()];
                    history += " " + std::to_string(at) + "->" + std::to_string(ack);
                }
                for (unsigned e : {position % script_depth, value}) // this line's first entry, the next line's first
                    history += " cq[" + std::to_string(e) + "]=" + std::to_string(ram.cq[e].cid) + "/" +
                                std::to_string(ram.cq[e].status);
                throw std::runtime_error(std::string(name) + " timeout, expected " + std::to_string(value) +
                                         " db=" + std::to_string(__atomic_load_n(db, __ATOMIC_ACQUIRE)) +
                                         " sq_tail=" + std::to_string(__atomic_load_n(&ram.tail, __ATOMIC_ACQUIRE)) +
                                         " ack=" + std::to_string(__atomic_load_n(ackp, __ATOMIC_ACQUIRE)) +
                                         " first=" + std::to_string(position) + history + " gap_us=" +
                                         std::to_string(gap_us) + " started " +
                                         std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(
                                                            now0 - gap_at).count()) +
                                         "us before this wait");
            }
    };
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string kind;
        unsigned count = 0, fault = 0;
        words >> kind >> count >> fault;
        bool write = kind[0] == 'w';
        kind = kind.substr(write);
        bool fused = kind.back() == 'f';
        if (fused)
            kind.pop_back();
        // A write is served like `live`: its data arrives right after the acknowledgement of the
        // previous wave, so a slot fill before the SQ doorbell would race with, and overwrite, that
        // payload. The slots are filled, and the payload validated, only once the doorbell rang.
        bool pre = !write && (kind == "pre" || kind == "nvme" || kind == "qid" || kind == "dupcid");
        for (unsigned first = 0; first < count;) {
            const unsigned wave = nv::wave_size(count - first, script_depth), tail = (position + wave) % script_depth;
            auto publish = [&](unsigned from, unsigned n) {
                for (unsigned k = from; k < from + n; ++k) {
                    // Ascending entries carry descending CIDs: match by CID, not position.
                    // Buffer slots are numbered by request index within the wave.
                    const unsigned req = wave - 1 - k, p = position + req;
                    auto* slot = ram.slots[req];
                    for (unsigned j = 0; j < 4096; ++j)
                        slot[j] = pages[(p % 32) * 4096 + j] ^ uint8_t(p >> (8 * (j & 1)));
                    auto& r = ram.cq[(position + k) % script_depth];
                    const bool bad = req == fault;
                    r.sq_head = tail;
                    r.sq_id = kind == "qid" && bad ? 2 : 1;
                    r.cid = kind == "dupcid" && bad ? (p - 1) % 65535 : p % 65535;
                    // Entry e is on its (e / depth + 1)th pass over the ring.
                    __atomic_store_n(&r.status, uint16_t((1 ^ (((position + k) / script_depth) & 1)) |
                                                              (kind == "nvme" && bad ? (0x2d << 1) | (2 << 9) : 0)),
                                     __ATOMIC_RELEASE);
                }
            };
            if (pre)
                publish(0, wave);
            await_db(&ram.tail, tail, "SQ doorbell");
            for (unsigned k = 0; k < wave; ++k) {
                const unsigned p = position + k;
                const auto cmd = ram.sq[p % script_depth];
                if (cmd.opcode != (write ? nv::kWrite : nv::kRead) || cmd.nsid != 1 || cmd.cid != p % 65535 ||
                    cmd.slba != 4096 + (count - 1 - first - k) % 4096 || cmd.prp1 != e.data_dma[k] || cmd.nlb ||
                    cmd.control != (write ? nv::kForceUnitAccess : 0))
                    throw std::runtime_error("malformed scripted SQE at SQ doorbell: op=" + std::to_string(cmd.opcode) +
                                             " nsid=" + std::to_string(cmd.nsid) + " cid=" + std::to_string(cmd.cid) +
                                             " slba=" + std::to_string(cmd.slba) + " prp1=" + std::to_string(cmd.prp1) +
                                             " want prp1=" + std::to_string(e.data_dma[k]) + " nlb=" +
                                             std::to_string(cmd.nlb) + " control=" + std::to_string(cmd.control) +
                                             " k=" + std::to_string(k));
                if (write)
                    for (unsigned j = 0; j < 4096; ++j)
                        if (ram.slots[k][j] != uint8_t(p * 131 + j)) {
                            std::string dump = "got";
                            for (unsigned t = 0; t < 8; ++t)
                                dump += " " + std::to_string(ram.slots[k][t]);
                            throw std::runtime_error("wrong scripted write payload: position " + std::to_string(p) +
                                                     " request " + std::to_string(k) + " byte " + std::to_string(j) +
                                                     " want " + std::to_string(uint8_t(p * 131 + j)) + " " + dump);
                        }
            }
            if (kind == "stop") { // exits without completions, after the initiator has polled
                ibv_dereg_mr(ack_mr);
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                return 0;
            }
            const bool ack_fails = kind == "ackfail" || (kind == "mwackfail" && first + wave == count);
            if (ack_fails) {
                // Revoke the key before publishing any CQEs the initiator can acknowledge.
                check(ibv_dereg_mr(ack_mr), "revoke CQ acknowledgement key");
                ack_mr = nullptr;
            }
            if (kind == "partial") {
                publish(0, wave / 2);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                publish(wave / 2, wave - wave / 2);
            } else if (!pre)
                publish(0, wave);
            if (!ack_fails && kind != "mwackfail" && kind != "qid" && kind != "dupcid") {
                await_db(ackp, tail, "CQ doorbell");
                seen[seen_i++ % seen.size()] = {position, tail};
            }
            first += wave;
            position += wave;
        }
    }
    if (ack_mr)
        ibv_dereg_mr(ack_mr);
    // Keep the target memory alive until the initiator has seen the last acknowledgement.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    return 0;
}
int run(const std::string& dir, const char* hca, int gid_index, const char* oracle, bool graph,
        unsigned read_blocks, uint64_t first_block, unsigned script_depth) {
    static Ram ram{};
    std::array<uint8_t, 4096> expected{}, media{};
    std::vector<uint8_t> pages(size_t(read_blocks) * 4096);
    // One host oracle names every block's bytes; the peer checks it against each SQE.
    if (!script_depth)
        read_file(oracle, read_blocks ? pages.data() : expected.data(), read_blocks ? pages.size() : expected.size());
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
    auto* ack_mr = script_depth ? ibv_reg_mr(pd, &ack, 4, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE) : nullptr;
    if (script_depth && !ack_mr)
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
    e.depth = e.buffer_slots = script_depth ? script_depth : depth;
    e.lba_bytes = 4096;
    e.ns_blocks = graph ? 257 : 16;
    if (script_depth)
        e.ns_blocks = 1 << 20;
    if (read_blocks)
        e.ns_blocks = first_block + read_blocks + 16;
    e.path_mtu = 128u << port.active_mtu;
    memcpy(e.gid, gid.raw, 16);
    auto region = [&](void* ptr, unsigned bytes) { return mflashkv_region{uintptr_t(ptr), mr->rkey, bytes}; };
    e.sq = region(ram.sq, sizeof(ram.sq));
    e.cq = region(ram.cq, sizeof(ram.cq));
    e.data = region(ram.slots, sizeof(ram.slots));
    e.sqdb = region(&ram.tail, 4);
    e.cqdb = script_depth ? mflashkv_region{uintptr_t(&ack), ack_mr->rkey, 4} : region(&ram.head, 4);
    for (unsigned i = 0; i < e.depth; ++i)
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
    } else if (read_blocks) {
        await_db(&ram.tail, read_blocks, "SQ doorbell");
        // Publish completions in reverse order; the initiator must match by CID, not position.
        for (unsigned k = 0; k < read_blocks; ++k) {
            unsigned slot = read_blocks - 1 - k;
            auto cmd = ram.sq[slot];
            if (cmd.opcode != nv::kRead || cmd.cid != slot || cmd.slba != first_block + slot ||
                cmd.nsid != 1 || cmd.prp1 != e.data_dma[slot] || cmd.nlb || cmd.control)
                throw std::runtime_error("malformed multi-block SQE at SQ doorbell");
            memcpy(ram.slots[slot], pages.data() + slot * 4096, 4096);
            auto& result = ram.cq[slot];
            result.sq_head = read_blocks;
            result.sq_id = 1;
            result.cid = cmd.cid;
            __atomic_store_n(&result.status, uint16_t(1), __ATOMIC_RELEASE);
        }
        await_db(&ram.head, read_blocks, "CQ doorbell");
    } else if (!script_depth)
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
    int rc = script_depth ? script(ram, dir, e, ack_mr, oracle, script_depth) : 0;
    check(ibv_destroy_qp(qp), "destroy QP");
    check(ibv_dereg_mr(mr), "deregister");
    check(ibv_destroy_cq(cq), "destroy CQ");
    check(ibv_dealloc_pd(pd), "dealloc PD");
    return rc ? rc : ibv_close_device(ctx);
}
} // namespace
int main(int argc, char** argv) {
    bool graph = argc == 6 && !strcmp(argv[5], "--graph");
    bool multi = argc == 8 && !strcmp(argv[5], "--read-blocks");
    bool scripted = argc == 7 && !strcmp(argv[5], "--script");
    if (argc != 5 && !graph && !multi && !scripted) {
        fprintf(stderr,
                "Usage: ram_target RUN_DIR HCA GID_INDEX EXPECTED_4096B [--graph]\n"
                "       ram_target RUN_DIR HCA GID_INDEX ORACLE_Nx4096B --read-blocks N FIRST_BLOCK\n"
                "       ram_target RUN_DIR HCA GID_INDEX ORACLE_32x4096B --script DEPTH\n");
        return 2;
    }
    try {
        auto gid = number(argv[3]);
        if (gid > 255)
            return 2;
        unsigned read_blocks = 0;
        uint64_t first_block = 0;
        if (multi) {
            read_blocks = number(argv[6]);
            first_block = number(argv[7]);
            if (!read_blocks || read_blocks >= depth || !first_block)
                return 2;
        }
        unsigned script_depth = 0;
        if (scripted) {
            script_depth = number(argv[6]);
            if (!(script_depth == 256 || script_depth == 512 || script_depth == 1024 || script_depth == 2048) ||
                script_depth > ram_depth)
                return 2;
        }
        return run(argv[1], argv[2], gid, argv[4], graph, read_blocks, first_block, script_depth);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
