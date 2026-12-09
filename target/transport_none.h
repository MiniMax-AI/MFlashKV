/* TRANSPORT=none: no remote initiators. Every QID is either idle or a local queue. */
static u32 target_state(struct kt_target *t)
{
    return atomic_read(&t->faulted)?MFLASHKV_FAULTED:t->state;
}
static int transport_prepare(struct kt_target *t,const char *target_hca) { return -EOPNOTSUPP; }
static int transport_connect(struct kt_target *t,const struct mflashkv_endpoint *peer) { return -EOPNOTSUPP; }
static int transport_stop(struct kt_target *t) { t->state=MFLASHKV_FAULTED;return 0; }
static bool transport_prepared(const struct kt_target *t) { return false; }
