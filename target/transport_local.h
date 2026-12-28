/* One QID per open file. VMAs retain that file, including after close(2). */
static int local_set_hbm(struct file *file, unsigned long arg)
{
    struct mflashkv_local_hbm h;
    int ret;
    if (copy_from_user(&h, (void __user *)arg, sizeof(h))) return -EFAULT;
    mutex_lock(&target_lock);
    ret = lifecycle == READY ? set_hbm(file, &h.target) : -ENODEV;
    if (!ret) {
        struct kt_target *q = &targets[h.target.index][h.target.qid - 1];
        q->ipc = h.ipc;
        q->has_ipc = true;
    }
    mutex_unlock(&target_lock);
    return ret;
}

static unsigned long local_sqdb(struct kt_target *q)
{
    return NVME_REG_DBS + 2UL * q->ep.qid * q->ep.db_stride;
}

static int local_claim(struct file *file, struct kt_target *q, unsigned int index,
                       struct mflashkv_local_claim __user *out)
{
    int ret;
    if (file->private_data || q->state == MFLASHKV_PREPARED || q->local_claimed)
        return -EBUSY;
    if (q->state != MFLASHKV_NVME_READY && q->state != MFLASHKV_CONNECTED) return -ESTALE;
#ifdef MFLASHKV_SHARED
    if (shared) {
        ret = shared_claim(q, out);
        if (ret) return ret;
    }
#endif
    if (hbm) {
        if (!q->hbm_owner || !q->has_ipc) return -ENODATA;
        if (copy_to_user(&out->ipc, &q->ipc, sizeof(q->ipc))) return -EFAULT;
        if (q->state != MFLASHKV_CONNECTED) {
            ret = prepare_hbm_queue(q, index);
            if (ret) { q->state = MFLASHKV_FAULTED; return ret; }
        }
    }
    q->ep.sqdb.addr = offset_in_page(local_sqdb(q));
    q->ep.cqdb.addr = q->ep.sqdb.addr + q->ep.db_stride;
    q->ep.sqdb.bytes = PAGE_ALIGN(q->ep.cqdb.addr + sizeof(u32));
    q->state = MFLASHKV_CONNECTED;
    q->local_claimed = true;
    smp_store_release(&file->private_data, q);
    return 0;
}

static int insert_dram_pages(struct vm_area_struct *vma, unsigned long addr, void *cpu, size_t bytes)
{
    struct page *page = virt_to_page(cpu);
    unsigned long end = addr + bytes;
    for (; addr < end; addr += PAGE_SIZE, ++page) {
        int ret = vm_insert_page(vma, addr, page);
        if (ret) return ret;
    }
    return 0;
}

static int local_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct kt_target *q = smp_load_acquire(&file->private_data);
    size_t bytes = vma->vm_end - vma->vm_start;
    unsigned long page = vma->vm_pgoff, addr = vma->vm_start;
    unsigned int i;
    if (!q || !(vma->vm_flags & VM_SHARED)) return -EINVAL;
    vma->vm_pgoff = 0; /* The selected resource maps from its own first page. */
    if (page == MFLASHKV_LOCAL_DB_OFFSET >> PAGE_SHIFT) {
        resource_size_t base = pci_resource_start(q->ssd, 0) + (local_sqdb(q) & PAGE_MASK);
        if (bytes != q->ep.sqdb.bytes) return -EINVAL;
        vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
        return vm_iomap_memory(vma, base, bytes);
    }
    if (hbm) return -EINVAL; /* The owner exports GPU queues and slots through IPC. */
#ifdef MFLASHKV_SHARED
    if (shared && (page == MFLASHKV_LOCAL_QUEUE_OFFSET >> PAGE_SHIFT ||
                   page == MFLASHKV_LOCAL_CQ_OFFSET >> PAGE_SHIFT)) {
        bool sq = page == MFLASHKV_LOCAL_QUEUE_OFFSET >> PAGE_SHIFT;
        struct nvme_queue *n = q->native;
        size_t size = n->q_depth * (sq ? 64U : 16U);
        if (bytes != PAGE_ALIGN(size)) return -EINVAL;
        return dma_mmap_coherent(&q->ssd->dev, vma, sq ? n->sq_cmds : (void *)n->cqes,
                                 sq ? n->sq_dma_addr : n->cq_dma_addr, size);
    }
#endif
    if (page == MFLASHKV_LOCAL_QUEUE_OFFSET >> PAGE_SHIFT) {
        if (bytes != q->queue_bytes) return -EINVAL;
        return insert_dram_pages(vma, addr, q->queues, bytes);
    }
    if (page != MFLASHKV_LOCAL_DATA_OFFSET >> PAGE_SHIFT || bytes != q->pool_bytes)
        return -EINVAL;
    for (i = 0; i < q->data_chunks; ++i) {
        size_t len = chunk_bytes(q, i);
        int ret = insert_dram_pages(vma, addr, q->data[i], len);
        if (ret) return ret;
        addr += len;
    }
    return 0;
}
