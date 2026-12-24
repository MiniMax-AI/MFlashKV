/* Experimental, trusted clients and disposable filesystems only. The inode is
 * private to the target, even if the process that claimed a queue dies. */
#include <linux/pagemap.h>
#include <linux/namei.h>
#include <linux/sizes.h>

static struct file *scratch_file;
static u64 *scratch_map;
static u64 scratch_entries;
static sector_t scratch_first; /* filesystem-relative 4 KiB blocks, zero until pinned */

/* Pin the selected directory until the native controller and its serial have
 * been checked. Do not create even an empty file on a mismatched device. */
static struct block_device *open_scratch_dir(void)
{
    struct file *dir = filp_open(shared, O_PATH | O_DIRECTORY, 0);
    struct super_block *sb, *root_sb;
    struct block_device *bdev, *root_dev;
    struct path root;
    int ret;

    if (IS_ERR(dir))
        return ERR_CAST(dir);
    sb = file_inode(dir)->i_sb;
    bdev = sb->s_bdev;
    ret = -EOPNOTSUPP;
    if (!bdev || strcmp(sb->s_type->name, "ext4") || sb->s_blocksize != SZ_4K || sb_rdonly(sb))
        goto fail;
    ret = kern_path("/", LOOKUP_DIRECTORY, &root);
    if (ret)
        goto fail;
    root_sb = root.dentry->d_sb;
    root_dev = root_sb->s_bdev;
    /* Exclude the root controller. A standalone initramfs is also usable for tests. */
    if (root_dev) {
        struct device *parent = disk_to_dev(root_dev->bd_disk)->parent;

        if (!parent || parent == disk_to_dev(bdev->bd_disk)->parent)
            ret = -EBUSY;
    } else if (strcmp(root_sb->s_type->name, "rootfs")) {
        ret = -EOPNOTSUPP;
    }
    path_put(&root);
    if (ret)
        goto fail;
    scratch_file = dir;
    return bdev;
fail:
    filp_close(dir, NULL);
    return ERR_PTR(ret);
}

/* fallocate alone leaves unwritten extents. Initialize every byte through
 * ext4 before allowing even a read, including after reusing an old cache. */
static int init_scratch(loff_t bytes)
{
    struct file *f = scratch_file;
    loff_t pos = 0;
    void *zero;
    int ret;

    ret = vfs_fallocate(f, 0, 0, bytes);
    if (ret)
        return ret;
    zero = kzalloc(SZ_64K, GFP_KERNEL);
    if (!zero)
        return -ENOMEM;
    while (pos < bytes) {
        ssize_t n = kernel_write(f, zero, SZ_64K, &pos);
        if (n != SZ_64K) {
            ret = n < 0 ? n : -EIO;
            break;
        }
        cond_resched();
    }
    kfree(zero);
    return ret ? ret : vfs_fsync(f, 0);
}

/* Treat the whole session as outstanding direct I/O. Never accept a pathname
 * to an existing file or a user-provided physical offset. */
static int pin_scratch(loff_t bytes)
{
    struct file *f;
    struct inode *inode;
    sector_t blocks = bytes >> 12, first = 0, prev = 0, i;
    struct super_block *sb = file_inode(scratch_file)->i_sb;
    sector_t start = get_start_sect(sb->s_bdev) >> 3;
    unsigned int shift = __ffs64(blocks);
    bool split = false;
    sector_t capacity = i_size_read(sb->s_bdev->bd_inode) >> 12;
    int ret;

    if (blocks > capacity || bytes > sb->s_maxbytes)
        return -EFBIG;
    f = file_open_root(&scratch_file->f_path, ".", O_TMPFILE | O_EXCL | O_RDWR | O_LARGEFILE, 0600);
    if (IS_ERR(f))
        return PTR_ERR(f);
    filp_close(scratch_file, NULL);
    scratch_file = f;
    inode = file_inode(f);
    if (inode->i_sb != sb || !S_ISREG(inode->i_mode) || inode->i_nlink || IS_DAX(inode) ||
        IS_ENCRYPTED(inode) || IS_VERITY(inode) || IS_IMMUTABLE(inode) || IS_APPEND(inode))
        return -EOPNOTSUPP;
    f->f_mode |= FMODE_NONOTIFY;
    ret = init_scratch(bytes);
    if (ret)
        return ret;
    file_start_write(f);
    inode_lock(inode);
    if (inode->i_nlink || file_count(f) != 1 || mapping_mapped(f->f_mapping) ||
        i_size_read(inode) != bytes) {
        ret = -EBUSY;
    } else {
        ret = invalidate_inode_pages2(f->f_mapping);
        if (!ret)
            inode_dio_begin(inode);
    }
    /* ext4_bmap takes the inode lock itself on some supported kernels. */
    inode_unlock(inode);
    if (ret) {
        file_end_write(f);
        return ret;
    }
    for (i = 0; i < blocks; i++) {
        sector_t block = i;

        ret = bmap(inode, &block);
        if (ret)
            goto out;
        if (!block || block >= capacity) {
            ret = -EIO;
            goto out;
        }
        if (!i)
            first = block;
        else if (block != prev + 1) {
            /* A power-of-two chunk may never straddle a discontinuity. */
            shift = min_t(unsigned int, shift, __ffs64(i));
            split = true;
        }
        prev = block;
        cond_resched();
    }
    if (split) {
        scratch_entries = blocks >> shift;
        if (scratch_entries > INT_MAX / sizeof(*scratch_map)) {
            ret = -E2BIG;
            goto out;
        }
        scratch_map = kvmalloc_array(scratch_entries, sizeof(*scratch_map), GFP_KERNEL);
        if (!scratch_map) {
            ret = -ENOMEM;
            goto out;
        }
        for (i = 0; i < scratch_entries; i++) {
            sector_t block = i << shift;

            ret = bmap(inode, &block);
            if (ret || !block || block > capacity - (1ULL << shift)) {
                ret = ret ? ret : -EIO;
                goto out;
            }
            scratch_map[i] = start + block;
            cond_resched();
        }
        pr_info("mflashkv_target: scratch %llu entries of %llu blocks each\n",
                scratch_entries, 1ULL << shift);
    }
    scratch_first = first;
    __sb_writers_release(inode->i_sb, SB_FREEZE_WRITE); /* STOP can run on another thread */
    return 0;
out:
    inode_dio_end(inode);
    file_end_write(f);
    return ret;
}

static void close_scratch(void)
{
    struct inode *inode = file_inode(scratch_file);

    if (scratch_first) {
        inode_dio_end(inode);
        __sb_writers_acquired(inode->i_sb, SB_FREEZE_WRITE);
        file_end_write(scratch_file);
        scratch_first = 0;
    }
    kvfree(scratch_map);
    scratch_map = NULL;
    scratch_entries = 0;
    filp_close(scratch_file, NULL);
    scratch_file = NULL;
}
