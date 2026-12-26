/* Optional CUDA Local path. The native PCI driver owns the controller,
 * SQ/CQ allocations and doorbells for the entire session. */
#include <linux/blk-mq.h>
#include <linux/blkdev.h>
#include <linux/nvme_ioctl.h>
#include <linux/version.h>
#include "nvme_queue.generated.h"

#if !defined(CONFIG_X86_64) || \
    (!(LINUX_VERSION_MAJOR == 5 && LINUX_VERSION_PATCHLEVEL == 15) && \
     !(LINUX_VERSION_MAJOR == 6 && LINUX_VERSION_PATCHLEVEL == 8))
#error "Shared requires x86-64 Linux 5.15 or 6.8"
#endif

static struct block_device *shared_disk;
static struct request_queue **poll_enabled;
static unsigned int nr_enabled;

int nvme_submit_sync_cmd(struct request_queue *q, struct nvme_command *cmd,
                         void *buffer, unsigned int bufflen);

static int check_shared_format(struct nvme_ctrl *ctrl, u32 nsid)
{
    struct nvme_command cmd = {};
    struct nvme_id_ns *ns = kmalloc(sizeof(*ns), GFP_KERNEL);
    int ret;

    if (!ns)
        return -ENOMEM;
    cmd.identify.opcode = nvme_admin_identify;
    cmd.identify.cns = NVME_ID_CNS_NS;
    cmd.identify.nsid = cpu_to_le32(nsid);
    ret = nvme_submit_sync_cmd(ctrl->admin_q, &cmd, ns, sizeof(*ns));
    if (!ret && nvme_lba_bytes(ns) != bdev_logical_block_size(shared_disk)) {
        pr_err("mflashkv_target: unsupported NVMe LBA format on %pg (FLBAS=%#x DPS=%#x)\n",
               shared_disk, ns->flbas, ns->dps);
        ret = -EINVAL;
    }
    kfree(ns);
    return ret > 0 ? -EIO : ret;
}

/* Bit indices from drivers/nvme/host/pci.c. */
enum { NVMEQ_ENABLED = 0, NVMEQ_SQ_CMB = 1, NVMEQ_POLLED = 3 };

#ifdef BLK_OPEN_READ
#define SHARED_MODE (BLK_OPEN_READ | BLK_OPEN_WRITE | BLK_OPEN_EXCL)
static struct bdev_handle *shared_handle;

static struct block_device *open_shared_disk(void)
{
    shared_handle = bdev_open_by_path(shared, SHARED_MODE, &shared_disk, NULL);
    return IS_ERR(shared_handle) ? ERR_CAST(shared_handle) : shared_handle->bdev;
}

static void close_shared_disk(void)
{
    bdev_release(shared_handle);
}
#else
#define SHARED_MODE (FMODE_READ | FMODE_WRITE | FMODE_EXCL)
static struct block_device *open_shared_disk(void)
{
    return blkdev_get_by_path(shared, SHARED_MODE, &shared_disk);
}

static void close_shared_disk(void)
{
    blkdev_put(shared_disk, SHARED_MODE);
}
#endif

/* Poll hctxs in every namespace of this tag set point to the same NVMe
 * queues. Drain before clearing POLL, as in Linux 5.15 queue_poll_store().
 * Do not stop or remap any IRQ hctx. */
static int reserve_poll_queues(struct request_queue *queue, struct pci_dev *ssd,
                               unsigned int nsid, unsigned int stride)
{
    struct blk_mq_tag_set *set = queue->tag_set;
    struct blk_mq_hw_ctx *hctx;
    struct request_queue *ns;
    unsigned long idx;
    unsigned int i, count = 0, polls = 0;
    int ret = -EOPNOTSUPP;

    if (set->queue_depth > MFLASHKV_SHARED_CID_BASE)
        return -EOPNOTSUPP;
    mutex_lock(&set->tag_list_lock);
    queue_for_each_hw_ctx(queue, hctx, idx) {
        struct nvme_queue *n = hctx->driver_data;
        struct kt_target *q;

        if (hctx->type != HCTX_TYPE_POLL)
            continue;
        if (polls == MFLASHKV_QPS) {
            pr_err("mflashkv_target: Shared supports at most %u poll queues\n", MFLASHKV_QPS);
            goto out;
        }

        /* Local kernels use ordinary 64-byte SQEs and MMIO doorbells. */
        if (n->dev != pci_get_drvdata(ssd) || n->qid != idx + 1 ||
            !test_bit(NVMEQ_ENABLED, &n->flags) || !test_bit(NVMEQ_POLLED, &n->flags) ||
            test_bit(NVMEQ_SQ_CMB, &n->flags) || n->sqes != 6 || n->dbbuf_sq_db ||
            n->q_depth > MFLASHKV_DEPTH) {
            pr_err("mflashkv_target: unsupported poll queue %u (depth=%u sqes=%u flags=%lx dbbuf=%u)\n",
                   n->qid, n->q_depth, n->sqes, n->flags, !!n->dbbuf_sq_db);
            goto out;
        }
        q = &targets[0][polls++];
        q->native = n;
        q->ssd = ssd;
        q->ep.abi = MFLASHKV_ABI;
        q->ep.qid = n->qid;
        q->ep.depth = q->ep.buffer_slots = n->q_depth;
        q->ep.buffer_kind = MFLASHKV_BUFFER_SHARED;
        q->ep.nsid = nsid;
        q->ep.db_stride = stride;
        q->ep.lba_bytes = bdev_logical_block_size(shared_disk);
        q->ep.ns_blocks = i_size_read(shared_disk->bd_inode) / q->ep.lba_bytes;
    }
    if (!polls) {
        pr_err("mflashkv_target: Shared requires nvme.poll_queues at controller initialization\n");
        goto out;
    }
    list_for_each_entry(ns, &set->tag_list, tag_set_list)
        count++;
    poll_enabled = kcalloc(count, sizeof(*poll_enabled), GFP_KERNEL);
    if (!poll_enabled) {
        ret = -ENOMEM;
        goto out;
    }
    list_for_each_entry(ns, &set->tag_list, tag_set_list) {
        if (!test_bit(QUEUE_FLAG_POLL, &ns->queue_flags))
            continue;
        if (!blk_get_queue(ns)) {
            while (nr_enabled)
                blk_put_queue(poll_enabled[--nr_enabled]);
            kfree(poll_enabled);
            ret = -ENODEV;
            goto out;
        }
        poll_enabled[nr_enabled++] = ns;
    }
    for (i = 0; i < nr_enabled; i++) {
        ns = poll_enabled[i];
        blk_mq_freeze_queue(ns);
        blk_queue_flag_clear(QUEUE_FLAG_POLL, ns);
        blk_mq_unfreeze_queue(ns);
    }
    queue_count = polls;
    queue_depth = targets[0][0].ep.depth;
    ret = 0;
out:
    mutex_unlock(&set->tag_list_lock);
    return ret;
}

static void shared_detach(void)
{
    unsigned int i;
    for (i = 0; i < queue_count; i++)
        free_slots(&targets[0][i]);
    for (i = 0; i < nr_enabled; i++) {
        blk_queue_flag_set(QUEUE_FLAG_POLL, poll_enabled[i]);
        blk_put_queue(poll_enabled[i]);
    }
    kfree(poll_enabled);
    close_shared_disk();
    shared_disk = NULL;
    created[0] = 0;
}

static int shared_start(void)
{
    struct request_queue *queue;
    struct device *ctrl;
    struct pci_dev *ssd;
    void __iomem *bar;
    sector_t start;
    unsigned int i, stride;
    int nsid, ret = -EINVAL;

    shared_disk = open_shared_disk();
    if (IS_ERR(shared_disk))
        return PTR_ERR(shared_disk);
    start = get_start_sect(shared_disk);
    if (!bdev_is_partition(shared_disk) || !start || !IS_ALIGNED(start, 8)) {
        pr_err("mflashkv_target: Shared requires a 4 KiB-aligned NVMe partition, got %pg\n",
               shared_disk);
        goto put_disk;
    }
    queue = bdev_get_queue(shared_disk);
    ctrl = disk_to_dev(shared_disk->bd_disk)->parent;
    if (!ctrl || !ctrl->parent || !dev_is_pci(ctrl->parent) || !queue->tag_set ||
        bdev_read_only(shared_disk) || bdev_is_zoned(shared_disk) ||
        i_size_read(shared_disk->bd_inode) < 4096)
        goto put_disk;
    ssd = to_pci_dev(ctrl->parent);
    if (!ssd->driver || strcmp(ssd->driver->name, "nvme"))
        goto put_disk;
    nsid = shared_disk->bd_disk->fops->ioctl(shared_disk, SHARED_MODE, NVME_IOCTL_ID, 0);
    if (nsid <= 0)
        goto put_disk;
    ret = check_shared_format(dev_get_drvdata(ctrl), nsid);
    if (ret)
        goto put_disk;
    bar = pci_iomap(ssd, 0, sizeof(u64));
    if (!bar) {
        ret = -ENOMEM;
        goto put_disk;
    }
    stride = 4U << NVME_CAP_STRIDE(readq(bar + NVME_REG_CAP));
    pci_iounmap(ssd, bar);
    ret = reserve_poll_queues(queue, ssd, nsid, stride);
    if (ret)
        goto put_disk;
    for (i = 0; i < queue_count; i++) {
        ret = alloc_slots(&targets[0][i]);
        if (ret) {
            shared_detach();
            return ret;
        }
    }
    created[0] = queue_count;
    __module_get(THIS_MODULE);
    pr_info("mflashkv_target: shared %pg, NSID %d, %u poll queues starting at QID %u, depth %u\n",
            shared_disk, nsid, queue_count, targets[0][0].ep.qid, queue_depth);
    return 0;
put_disk:
    close_shared_disk();
    return ret;
}

static int shared_stop(void)
{
    unsigned int i;
    if (!shared_disk)
        return 0;
    /* A crashed client may have left SSD DMA in flight. Retain its slots. */
    for (i = 0; i < queue_count; i++)
        if (targets[0][i].state == MFLASHKV_FAULTED)
            return -EIO;
    shared_detach();
    module_put(THIS_MODULE);
    return 0;
}

static int shared_claim(struct kt_target *q, struct mflashkv_local_claim __user *out)
{
    struct nvme_queue *n = q->native;
    struct mflashkv_shared_queue initial = {
        .sq_tail = n->sq_tail, .cq_head = n->cq_head, .cq_phase = n->cq_phase,
        /* Linux partition offsets use 512-byte sectors for every NVMe LBA format. */
        .partition_start = get_start_sect(shared_disk) >> 3,
        /* x86 dma_mmap_coherent exports direct allocations as PFNs and
         * IOMMU-remapped page arrays as ordinary user pages. */
        .flags = (is_vmalloc_addr(n->sq_cmds) ? 0 : MFLASHKV_SHARED_SQ_IO) |
                 (is_vmalloc_addr(n->cqes) ? 0 : MFLASHKV_SHARED_CQ_IO),
    };
    return copy_to_user(&out->shared, &initial, sizeof(initial)) ? -EFAULT : 0;
}

/* Called after the last finish. The file still owns all mappings until
 * release, so no other opener can race the handoff. */
static int shared_return(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct mflashkv_shared_queue final;
    struct kt_target *q;
    int ret = -EINVAL;
    if (cmd == MFLASHKV_LOCAL_RETURN && copy_from_user(&final, (void __user *)arg, sizeof(final)))
        return -EFAULT;
    mutex_lock(&target_lock);
    q = file->private_data;
    if (!q || q->state != MFLASHKV_CONNECTED)
        goto out;
    if (cmd == MFLASHKV_LOCAL_RETURN) {
        struct nvme_queue *n = q->native;
        if (final.sq_tail >= n->q_depth || final.cq_head >= n->q_depth || final.cq_phase > 1)
            goto out;
        n->sq_tail = n->last_sq_tail = final.sq_tail;
        n->cq_head = final.cq_head;
        n->cq_phase = final.cq_phase;
    }
    q->state = MFLASHKV_LOCAL_RETIRED;
    ret = 0;
out:
    mutex_unlock(&target_lock);
    return ret;
}
