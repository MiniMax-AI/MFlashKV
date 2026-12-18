// Private ABI boundary with the libbkcl xshmem IBGDA host API. The linked
// library must match these C++ signatures and struct layouts. Check both
// against xshmem/ibgda/{ibgda,ibgda_mlx5}.h when upgrading BKCL.
#pragma once

#include <infiniband/verbs.h>
#include <stdint.h>

struct mlx5dv_devx_obj;

namespace baidu {
namespace xpu {
namespace bkcl {
namespace xshmem {

#define IBGDA_CQE_SIZE 64
#define IBGDA_DBR_SIZE 256
#define IBGDA_SQ_WQE_SIZE 0x40
#define IBGDA_RQ_WQE_SIZE 0x10

struct ibgda_mlx5_mem_object {
    uint32_t size;
    uint32_t real_size;
    void* hptr;
    void* aligned_hptr;
    void* dptr;
    void* aligned_dptr;
    void* umem;
};

struct ibgda_mlx5_cq {
    struct mlx5dv_devx_obj* devx_cq;
    uint32_t cqn;
    uint32_t num_cqe;
    struct ibgda_mlx5_mem_object* cq_mem;
    struct ibgda_mlx5_mem_object* dbr_mem;
    uint64_t cq_offset;
    uint64_t dbr_offset;
    void* uar;
    void* cq;
    void* dbrec;
};

struct ibgda_mlx5_qp {
    struct mlx5dv_devx_obj* devx_qp;
    uint32_t qpn;
    uint32_t sq_wqe_cnt;
    uint32_t rq_wqe_cnt;
    uint64_t sq_offset;
    uint64_t rq_offset;
    struct ibgda_mlx5_mem_object* wq_mem;
    struct ibgda_mlx5_mem_object* dbr_mem;
    uint64_t wq_offset;
    uint64_t dbr_offset;
    void* uar;
    uint32_t uar_size;
    void* uar_hptr;
    void* uar_dptr;
    void* sq;
    void* sq_dbrec;
    void* rq;
    void* rq_dbrec;
};

typedef struct ibgda_mlx5_cq ibgda_cq_t;
typedef struct ibgda_mlx5_qp ibgda_qp_t;
typedef struct ibgda_mlx5_mem_object ibgda_mem_object_t;

int ibgda_register_mem_object(struct ibv_context* context, ibgda_mem_object_t* mem_obj);
void ibgda_unregister_mem_object(ibgda_mem_object_t* mem_obj);
int ibgda_alloc_uar(struct ibv_context* context, void** uar, uint32_t* size, void** uar_hptr);
void ibgda_free_uar(void* uar);
int ibgda_create_cq(struct ibv_context* context, uint32_t page_size, ibgda_cq_t* cq);
int ibgda_create_qp(struct ibv_pd* pd, ibgda_cq_t* send_cq, ibgda_cq_t* recv_cq, void* uar,
                    uint32_t page_size, ibgda_qp_t* qp);
int ibgda_modify_qp_rst2init(ibgda_qp_t* qp, uint8_t ib_port = 1);
int ibgda_modify_qp_init2rtr(ibgda_qp_t* qp, struct ibv_pd* pd, enum ibv_mtu mtu, uint8_t sgid_idx,
                             uint8_t sl, uint8_t tclass, uint32_t rem_qpn, uint32_t recv_psn,
                             union ibv_gid* dgid, int user_udp_port = -1,
                             uint8_t link_layer = IBV_LINK_LAYER_ETHERNET, uint16_t dlid = 0,
                             uint8_t ib_port = 1);
int ibgda_modify_qp_rtr2rts(ibgda_qp_t* qp, int send_psn);
void ibgda_destroy_qp(ibgda_qp_t* qp);
void ibgda_destroy_cq(ibgda_cq_t* cq);

int ibgda_register_uar(void* hptr, uint64_t size, void** dptr);

} // namespace xshmem
} // namespace bkcl
} // namespace xpu
} // namespace baidu

// BKCL RDMA symbol wrapper (initializes libmlx5/devx dynamic dispatch table).
extern int wrap_init_rdma_symbols();
