#pragma once
#include "mflashkv/hip.hpp"

namespace mflashkv::hip::detail {
int query_local_link(const IoLink*, LinkLifecycle*);
int close_local_link(IoLink*);
// Whether this process has opened a local link. finish_batches then launches the
// wider block that copies staging slots in parallel.
bool local_links_used();
} // namespace mflashkv::hip::detail
