#pragma once
#ifdef __KERNEL__
#include <linux/errno.h>
#else
#include <errno.h>
#endif

/* Expand each device-mapped SG segment independently. Never infer contiguity
 * between segments, or accept a slot crossing a segment boundary. */
static inline int mflashkv_append_dma_slots_stride(unsigned long long *slots,
    unsigned int *count, unsigned int capacity,
    unsigned long long address, unsigned long long bytes,
    unsigned int stride)
{
    unsigned long long n;
    unsigned int i;
    if ((stride != 4096U && stride != 8192U) || !address || (address & 4095) ||
        !bytes || (bytes % stride) != 0 ||
        address > ~0ULL - (bytes - 1) || *count > capacity)
        return -EINVAL;
    n = bytes / stride;
    if (n > capacity - *count)
        return -EINVAL;
    for (i = 0; i < n; ++i)
        slots[(*count)++] = address + (unsigned long long)i * stride;
    return 0;
}

static inline int mflashkv_append_dma_slots(unsigned long long *slots,
    unsigned int *count, unsigned int capacity,
    unsigned long long address, unsigned long long bytes)
{
    return mflashkv_append_dma_slots_stride(slots, count, capacity, address, bytes, 4096U);
}

/* NVMe queues use PC=1. Validate continuity in the SSD's mapped address space,
 * independently of CUDA virtual addresses and of the NIC's DMA mapping. */
static inline int mflashkv_contiguous_dma_slots(const unsigned long long *slots,
    unsigned int count, unsigned int first, unsigned int pages)
{
    unsigned int i;
    if (!pages || first > count || pages > count - first)
        return -EINVAL;
    for (i = 1; i < pages; ++i)
        if (slots[first] > ~0ULL - (unsigned long long)i * 4096 ||
            slots[first + i] != slots[first] + (unsigned long long)i * 4096)
            return -EXDEV;
    return 0;
}

struct mflashkv_dma_slice {
    unsigned long long address,bytes,skip,remaining;
};

/* Select only the requested byte range from an already device-mapped segment.
 * The caller carries skip/remaining across SG segments. */
static inline int mflashkv_slice_dma_segment(unsigned long long address,
    unsigned long long bytes,unsigned long long skip,
    unsigned long long remaining,struct mflashkv_dma_slice *slice)
{
    unsigned long long take;
    if (!bytes || !remaining || address > ~0ULL - (bytes - 1))
        return -EINVAL;
    slice->address=0;slice->bytes=0;slice->remaining=remaining;
    if (skip >= bytes) { slice->skip=skip-bytes;return 0; }
    take=remaining < bytes-skip ? remaining : bytes-skip;
    slice->address=address+skip;slice->bytes=take;
    slice->skip=0;slice->remaining=remaining-take;
    return 0;
}
