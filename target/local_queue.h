/* Included after the transport. A local queue reuses the per-QID DMA-BUF
 * fields of the HBM path: the GPU allocation holds only the SQ and the CQ. */
#define KT_LOCAL_BUFFERS 256
struct kt_local_buffer {
    struct list_head node;
    struct dma_buf *buffer;
    struct kt_hbm_map map;
    struct file *owner;
    unsigned int index;
};
static LIST_HEAD(local_buffers);
static unsigned int local_buffer_count;

static int delete_io_queues(struct kt_target *controller,struct kt_target *q)
{
    struct nvme_command cmd={};
    int ret;
    /* The controller completes or aborts every command of the SQ before this returns. */
    cmd.delete_queue.opcode=nvme_admin_delete_sq;cmd.delete_queue.qid=cpu_to_le16(q->ep.qid);
    ret=admin_submit(controller,&cmd);if(ret)return ret;
    memset(&cmd,0,sizeof(cmd));
    cmd.delete_queue.opcode=nvme_admin_delete_cq;cmd.delete_queue.qid=cpu_to_le16(q->ep.qid);
    return admin_submit(controller,&cmd);
}
/* The SSD's address of a byte range of a mapped DMA-BUF. The range must be
 * contiguous for the SSD: NVMe queues use PC=1 and a payload range is
 * addressed by one base. */
static int local_range(struct sg_table *sgt,u64 offset,u64 bytes,u64 *dma)
{
    struct scatterlist *sg;
    u64 skip=offset,remaining=bytes,next=0;
    unsigned int i;
    for_each_sg(sgt->sgl,sg,sgt->nents,i) {
        struct mflashkv_dma_slice part;
        int ret=mflashkv_slice_dma_segment(sg_dma_address(sg),sg_dma_len(sg),skip,remaining,&part);
        if(ret)return ret;
        skip=part.skip;
        if(!part.bytes)continue;
        if(remaining==bytes)*dma=part.address;
        else if(part.address!=next)return -EXDEV;
        next=part.address+part.bytes;remaining=part.remaining;
        if(!remaining)return (*dma&(PAGE_SIZE-1))?-EINVAL:0;
    }
    return -EINVAL;
}
static void local_fill(struct mflashkv_local_request *r,const struct kt_target *t)
{
    r->depth=r->qid?t->ep.depth:0;
    r->ns_blocks=t->ep.ns_blocks;r->lba_bytes=t->ep.lba_bytes;r->db_stride=t->ep.db_stride;
    r->nsid=t->ep.nsid;r->queue_count=queue_count;
    r->pci_domain=pci_domain_nr(t->ssd->bus);
    r->pci_bdf=(t->ssd->bus->number<<8)|t->ssd->devfn;
}
static int local_prepare(struct file *owner,struct mflashkv_local_request *r)
{
    struct kt_target *controller=&targets[r->index][0],*t=&targets[r->index][r->qid-1];
    const u64 sq_bytes=PAGE_ALIGN((u64)t->ep.depth*64),cq_bytes=PAGE_ALIGN((u64)t->ep.depth*16);
    struct dma_buf *buffer;
    u64 sq,cq;
    int ret;
    /* Module-wide HBM creates its queue pairs at PREPARE; the two are not combined. */
    if(hbm)return -EOPNOTSUPP;
    if(r->dma_buf_fd<0 || (r->offset&(PAGE_SIZE-1)))return -EINVAL;
    if(t->state || transport_prepared(t) || t->local_owner || t->hbm_buffer)return -EBUSY;
    buffer=dma_buf_get(r->dma_buf_fd);
    if(IS_ERR(buffer))return PTR_ERR(buffer);
    if(r->offset>buffer->size || sq_bytes+cq_bytes>buffer->size-r->offset){ret=-EINVAL;goto put;}
    ret=hbm_map(buffer,&t->ssd->dev,&t->hbm_ssd);if(ret)goto put;
    ret=local_range(t->hbm_ssd.sgt,r->offset,sq_bytes,&sq);
    if(!ret)ret=local_range(t->hbm_ssd.sgt,r->offset+sq_bytes,cq_bytes,&cq);
    if(ret)goto unmap;
    /* Move the QID from the target's DRAM queues onto the GPU's memory. */
    ret=delete_io_queues(controller,t);
    if(ret){t->state=MFLASHKV_FAULTED;goto unmap;}
    live_qps[r->index]--;
    t->sq_dma=sq;t->cq_dma=cq;t->hbm_buffer=buffer;
    ret=create_io_queues(controller,t);
    /* The controller may own a CQ on the GPU memory: only STOP may unmap it now. */
    if(ret){t->state=MFLASHKV_FAULTED;return ret;}
    live_qps[r->index]++;
    t->local_owner=owner;t->state=MFLASHKV_LOCAL;
    local_fill(r,t);
    pr_info("mflashkv_target: %s QID=%u is a local queue, depth=%u\n",pci_name(t->ssd),t->ep.qid,t->ep.depth);
    return 0;
unmap:
    hbm_unmap(buffer,&t->hbm_ssd);
put:
    dma_buf_put(buffer);return ret;
}
/* On failure with hbm_buffer still set the SSD may use the GPU memory: the
 * caller must STOP the controller. */
static int local_release(unsigned int index,struct kt_target *t)
{
    struct kt_target *controller=&targets[index][0];
    int ret=delete_io_queues(controller,t);
    if(ret)return ret;
    live_qps[index]--;
    hbm_unmap(t->hbm_buffer,&t->hbm_ssd);
    dma_buf_put(t->hbm_buffer);t->hbm_buffer=NULL;t->local_owner=NULL;
    /* Back to the DRAM queues, ready for a remote or a local initiator. */
    memset(t->queues,0,t->queue_bytes);
    t->sq_dma=t->queues_dma;t->cq_dma=t->queues_dma+(size_t)t->ep.depth*64;
    ret=create_io_queues(controller,t);
    if(ret){t->state=MFLASHKV_FAULTED;return ret;}
    live_qps[index]++;t->state=MFLASHKV_NVME_READY;
    return 0;
}
static bool local_owner_active(unsigned int index,const struct file *owner)
{
    unsigned int j;
    for(j=0;j<queue_count;j++)
        if(targets[index][j].hbm_buffer && (!owner || targets[index][j].local_owner==owner))return true;
    return false;
}
/* Only once no queue can carry a command that names these pages. */
static void local_drop_buffers(unsigned int index,const struct file *owner)
{
    struct kt_local_buffer *b,*next;
    list_for_each_entry_safe(b,next,&local_buffers,node) {
        if(b->index!=index || (owner && b->owner!=owner))continue;
        hbm_unmap(b->buffer,&b->map);dma_buf_put(b->buffer);
        list_del(&b->node);kfree(b);local_buffer_count--;
    }
}
static int local_map(struct file *owner,struct mflashkv_local_buffer *r)
{
    struct kt_target *t=&targets[r->index][0];
    struct kt_local_buffer *b;
    int ret;
    if(r->dma_buf_fd<0 || !r->bytes || ((r->offset|r->bytes)&(PAGE_SIZE-1)))return -EINVAL;
    if(!t->ssd || created[r->index]!=queue_count)return -ENODEV;
    if(local_buffer_count>=KT_LOCAL_BUFFERS)return -ENOSPC;
    b=kzalloc(sizeof(*b),GFP_KERNEL);if(!b)return -ENOMEM;
    b->buffer=dma_buf_get(r->dma_buf_fd);
    if(IS_ERR(b->buffer)){ret=PTR_ERR(b->buffer);goto free;}
    if(r->offset>b->buffer->size || r->bytes>b->buffer->size-r->offset){ret=-EINVAL;goto put;}
    ret=hbm_map(b->buffer,&t->ssd->dev,&b->map);if(ret)goto put;
    ret=local_range(b->map.sgt,r->offset,r->bytes,&r->dma);
    if(ret){hbm_unmap(b->buffer,&b->map);goto put;}
    b->owner=owner;b->index=r->index;
    list_add(&b->node,&local_buffers);local_buffer_count++;
    return 0;
put:
    dma_buf_put(b->buffer);
free:
    kfree(b);return ret;
}
static long local_ioctl(struct file *f,unsigned int cmd,unsigned long arg)
{
    struct mflashkv_local_request r;
    struct mflashkv_local_buffer b;
    struct kt_target *t;
    long ret;
    if(cmd==MFLASHKV_LOCAL_MAP) {
        if(copy_from_user(&b,(void __user*)arg,sizeof(b)))return -EFAULT;
        if(b.index>=nbdfs)return -EINVAL;
        mutex_lock(&target_lock);
        ret=lifecycle==READY?local_map(f,&b):-ENODEV;
        mutex_unlock(&target_lock);
        if(!ret && copy_to_user((void __user*)arg,&b,sizeof(b)))ret=-EFAULT;
        return ret;
    }
    if(copy_from_user(&r,(void __user*)arg,sizeof(r)))return -EFAULT;
    if(r.index>=nbdfs || r.qid>queue_count || (!r.qid && cmd!=MFLASHKV_LOCAL_QUERY))return -EINVAL;
    mutex_lock(&target_lock);
    t=&targets[r.index][r.qid?r.qid-1:0];
    if(lifecycle!=READY || !t->ssd || created[r.index]!=queue_count)ret=-ENODEV;
    else if(cmd==MFLASHKV_LOCAL_QUERY){local_fill(&r,t);ret=0;}
    else if(cmd==MFLASHKV_LOCAL_PREPARE)ret=local_prepare(f,&r);
    else if(t->local_owner!=f)ret=-EPERM;
    else ret=local_release(r.index,t);
    mutex_unlock(&target_lock);
    if(!ret && cmd!=MFLASHKV_LOCAL_RELEASE && copy_to_user((void __user*)arg,&r,sizeof(r)))ret=-EFAULT;
    return ret;
}
/* The file that prepared local queues or mapped payload has closed. */
static int local_close(struct file *file)
{
    unsigned int i,j;
    int result=0;
    for(i=0;i<nbdfs;i++) {
        int ret=0;
        for(j=0;j<queue_count && !ret;j++) {
            struct kt_target *t=&targets[i][j];
            if(t->local_owner!=file)continue;
            ret=local_release(i,t);
            /* The QID is unusable but nothing of the GPU stays mapped for it. */
            if(ret && !t->hbm_buffer)ret=0;
        }
        /* A queue that cannot be deleted leaves only the controller stop. */
        if(ret)ret=target_stop(i);
        if(ret) {
            for(j=0;j<queue_count;j++)if(targets[i][j].local_owner==file)targets[i][j].local_owner=NULL;
            pr_err("mflashkv_target: local owner closed, stop failed %d; mappings retained\n",ret);
            result=ret;
        }else if(!local_owner_active(i,file))local_drop_buffers(i,file);
    }
    return result;
}
