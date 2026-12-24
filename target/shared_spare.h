/* A single interrupt-free pair for a scratch link.
 * Get Features only reports the negotiated limit. CREATE arbitrates
 * ownership. Never change Number of Queues or detach an IRQ queue. */
int nvme_get_features(struct nvme_ctrl *ctrl, unsigned int fid, unsigned int dword11,
                      void *buffer, size_t buflen, u32 *result);

static struct nvme_queue spare;
static struct nvme_ctrl *spare_ctrl;
static bool spare_cq_live, spare_sq_live;

static void free_spare(struct pci_dev *ssd)
{
    if (spare.sq_cmds)
        dma_free_coherent(&ssd->dev, spare.q_depth * 64, spare.sq_cmds, spare.sq_dma_addr);
    if (spare.cqes)
        dma_free_coherent(&ssd->dev, spare.q_depth * 16, spare.cqes, spare.cq_dma_addr);
    spare_ctrl = NULL;
}

/* Invoked with tag_list_lock held. Linux PCI queues are 1..nr_hw_queues.
 * Do not infer controller grants from the number of MSI-X vectors. */
static int prepare_spare(struct request_queue *queue, struct pci_dev *ssd,
                         unsigned int nsid, unsigned int stride)
{
    struct nvme_ctrl *ctrl = dev_get_drvdata(disk_to_dev(shared_disk->bd_disk)->parent);
    struct blk_mq_hw_ctx *hctx;
    struct kt_target *q = &targets[0][0];
    unsigned int used = 0, granted, depth = MFLASHKV_DEPTH;
    unsigned long idx;
    u32 result;
    int ret;

    if (!ctrl || READ_ONCE(ctrl->state) != NVME_CTRL_LIVE)
        return -ENODEV;
    queue_for_each_hw_ctx(queue, hctx, idx) {
        struct nvme_queue *n = hctx->driver_data;

        used++;
        if (!n || n->dev != pci_get_drvdata(ssd) || n->qid != used ||
            !test_bit(NVMEQ_ENABLED, &n->flags) || n->sqes != 6 ||
            n->dbbuf_sq_db || n->dbbuf_cq_db)
            return -EOPNOTSUPP;
        depth = min(depth, n->q_depth);
    }
    if (!used || used != queue->tag_set->nr_hw_queues || depth < 2)
        return -EOPNOTSUPP;
    ret = nvme_get_features(ctrl, NVME_FEAT_NUM_QUEUES, 0, NULL, 0, &result);
    if (ret)
        return ret > 0 ? -EIO : ret;
    granted = min(result & 0xffff, result >> 16) + 1;
    pr_info("mflashkv_target: %u negotiated queue pairs, %u used by Linux\n", granted, used);
    if (granted == used)
        return -ENOSPC;
    if (granted < used || granted > U16_MAX ||
        NVME_REG_DBS + 2UL * (used + 2) * stride > pci_resource_len(ssd, 0))
        return -EOPNOTSUPP;

    spare.qid = used + 1;
    spare.q_depth = depth;
    spare.cq_phase = 1;
    spare.sq_cmds = dma_alloc_coherent(&ssd->dev, depth * 64, &spare.sq_dma_addr, GFP_KERNEL);
    spare.cqes = dma_alloc_coherent(&ssd->dev, depth * 16, &spare.cq_dma_addr, GFP_KERNEL);
    if (!spare.sq_cmds || !spare.cqes) {
        free_spare(ssd);
        return -ENOMEM;
    }
    spare_ctrl = ctrl;
    q->sq_dma = spare.sq_dma_addr;
    q->cq_dma = spare.cq_dma_addr;
    init_shared_endpoint(q, &spare, ssd, nsid, stride);
    queue_count = 1;
    queue_depth = depth;
    return 0;
}

static bool spare_ready(void)
{
    return dev_get_drvdata(disk_to_dev(shared_disk->bd_disk)->parent) == spare_ctrl &&
           READ_ONCE(spare_ctrl->state) == NVME_CTRL_LIVE &&
           bdev_get_queue(shared_disk)->tag_set->nr_hw_queues + 1 == spare.qid;
}

/* Register hardware queues only on CLAIM, after the module and buffers
 * are pinned. A negative host error can mean an ambiguous completion. */
static int start_spare(struct kt_target *q)
{
    struct nvme_command cmd;
    int ret;

    if (!spare_ready())
        return -ESTALE;
    if (spare_sq_live)
        return 0;
    if (!spare_cq_live) {
        cmd = create_cq_command(q);
        ret = nvme_submit_sync_cmd(spare_ctrl->admin_q, &cmd, NULL, 0);
        if (ret)
            goto failed;
        spare_cq_live = true;
    }
    cmd = create_sq_command(q);
    ret = nvme_submit_sync_cmd(spare_ctrl->admin_q, &cmd, NULL, 0);
    if (ret)
        goto failed;
    spare_sq_live = true;
    pr_info("mflashkv_target: created private SQ/CQ %u\n", spare.qid);
    return 0;
failed:
    if (ret < 0)
        q->state = MFLASHKV_FAULTED;
    return ret < 0 ? ret : -EIO;
}

/* A successful Delete SQ cancels any commands still outstanding. Never
 * unmap DMA or reuse the QID on an ambiguous completion. */
static int stop_spare(void)
{
    struct nvme_command cmd = {};

    if (!spare_cq_live)
        return 0;
    if (!spare_ready())
        return -EIO;
    cmd.delete_queue.qid = cpu_to_le16(spare.qid);
    if (spare_sq_live) {
        cmd.delete_queue.opcode = nvme_admin_delete_sq;
        if (nvme_submit_sync_cmd(spare_ctrl->admin_q, &cmd, NULL, 0))
            return -EIO;
    }
    cmd.delete_queue.opcode = nvme_admin_delete_cq;
    if (nvme_submit_sync_cmd(spare_ctrl->admin_q, &cmd, NULL, 0))
        return -EIO;
    spare_sq_live = spare_cq_live = false;
    pr_info("mflashkv_target: deleted private SQ/CQ %u\n", spare.qid);
    return 0;
}
