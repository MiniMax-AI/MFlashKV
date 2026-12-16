#pragma once
static int validate_local_qids(const unsigned int *ids,unsigned int count,unsigned int limit)
{
    unsigned int i,j;
    for(i=0;i<count;i++) {
        if(!ids[i] || ids[i]>limit)return -EINVAL;
        for(j=0;j<i;j++)if(ids[j]==ids[i])return -EINVAL;
    }
    return 0;
}
static int local_access(const struct kt_target *q,const struct file *owner,unsigned int cmd)
{
    if(!q->local)
        return cmd==MFLASHKV_LOCAL_PREPARE || cmd==MFLASHKV_LOCAL_RELEASE?-EBUSY:0;
    if(cmd==MFLASHKV_LOCAL_PREPARE)return q->local_owner || q->state?-EBUSY:0;
    if(cmd==MFLASHKV_QUERY || cmd==MFLASHKV_LOCAL_RELEASE)
        return q->local_owner==owner?0:-EPERM;
    return -EBUSY;
}
/* SQ deletion completes/aborts its commands before CQ deletion. Any uncertain
 * outcome requires controller STOP; never retry just half the sequence. */
static int local_delete(struct kt_target *controller,struct kt_target *q,unsigned int qid)
{
    int ret;
    if(q->state==MFLASHKV_FAULTED)return -EIO;
    ret=delete_queue(controller,qid,true);
    if(!ret)ret=delete_queue(controller,qid,false);
    if(ret)q->state=MFLASHKV_FAULTED;
    return ret;
}
