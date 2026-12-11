# IoLink transport design

MFlashKV lets an accelerator read and write 4 KiB blocks on an NVMe SSD. The Linux target owns the SSD controller and exports its queues. Each IoLink connects an accelerator to one NVMe I/O queue pair. The application chooses a link for each request and owns the payload buffers.

## Batch interface

An `IoBatch` describes work for one link. It contains a request list, a device-side count and one result per request. Each request names a block relative to the link and supplies its own buffer address.

1. `submit_batches` reads each link's count and issues the first wave of requests. Independent work can run while the SSD processes that wave.
2. `finish_batches` completes the first wave, then issues and completes any remaining waves. Once finish completes on the stream, the application can inspect each result and consume successful reads.

Wave scheduling stays on the accelerator. Updating the requests and counts in device memory lets the application replay the same graph with a different workload. A link with a count of zero stays idle.

## Backends

All backends use the same batch descriptors in `mflashkv`. Each provides its own link setup and runs submit and finish on its native stream.

| Backend | Transport | Host API |
|---|---|---|
| NVIDIA CUDA | Local NVMe queue or RoCEv2 to a target on the SSD host | [mflashkv::cuda](include/mflashkv/cuda.hpp) |
| Ascend AIV | UDMA to a CPU target on the same host | [mflashkv::ascend](include/mflashkv/ascend.hpp) |
| NVIDIA CUDA on AWS EFA | SRD to a userspace target on the SSD host | [mflashkv::efa](include/mflashkv/efa.hpp) |

For the public types, buffer lifetimes and error handling, see the [API guide](API_IOLINK.md).

## AWS EFA

The EFA backend keeps the same contract (GPU-initiated I/O, CUDA Graph replay, one warp per link) but differs from the RoCE backend in four ways. The wire format is in [efa_uapi.h](include/mflashkv/efa_uapi.h).

**No EFA MRs over NVMe BAR space on current EC2 instances** (an EC2 system design choice, not an EFA limitation), so the initiator cannot RDMA-write the controller's doorbells. The [userspace target](target/efa/mflashkv_efa_target.c) owns the unbound controller through sysfs `resource0` and keeps its queues and 4 KiB data slots in hugepages. One relay thread per target forwards commands to the SQ, rings the doorbells and owns the CQ. It never copies payload.

**SRD is unordered.** Instead of SQEs plus a separate tail write (which SRD can deliver first), each wave writes one 64-byte *command record* per request into a command ring in target DRAM: the NVMe SQE, with the completion route (initiator address, key, data slot) in fields a 4 KiB read or write without metadata does not use, and a second copy of the CID in CDW15. The relay forwards records in order once both CID copies match the expected CID (CIDs advance modulo 65535, and unwritten entries hold 0xffff), validates each one, clears the route fields and rings the SQ doorbell. A record must be a single 4 KiB read or write of namespace 1 inside the namespace; the relay takes the PRP from the record's own data slot, and a rejected record stops the target. Only the command ring and the data slots are registered for remote writes; the SQ and CQ are not. A wave is one RDMA write (two at the ring wrap) and needs no fence. Write payload is pushed into the target slots and drained before its records are posted.

**Completions are pushed.** When the relay sees an NVMe completion, it posts an RDMA write with immediate data (`cid | status << 16`) to the command's route: the 4 KiB slot straight into the caller's buffer for a successful read, 4 bytes otherwise. Both QPs use `EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV`, so no receive buffers are posted. Write-with-immediate places the data before its completion, so `finish` only polls a receive CQ in local GPU memory; it never reads remote memory. The relay then rings the CQ head doorbell locally.

**No GPUNetIO.** The GPU builds `efa_io_tx_wqe` entries itself and writes them to the send queue's low-latency queue (LLQ) in the EFA BAR, mapped with `cudaHostRegisterIoMemory`. This needs root and is a known design problem of this prototype, not the intended long-term approach. Both CQs live in GPU memory (`EFADV_CQ_INIT_FLAGS_EXT_MEM_DMABUF`). Every WQE is signaled and gets its own doorbell: in our prototype, batching several GPU-written WQEs behind one doorbell stalled the queue. We have not root-caused this and it may be a bug in our WQE construction.

Each link has its own SRD QP and pair of GPU CQs; links can be spread over several local EFA NICs by creating one context per NIC. A target uses one SRD QP for all of its queues and an address handle per connected queue. Sharing initiator QPs across links (one QP per peer, address handles per WQE) is future work.

Each QP has a random QKEY, published in its endpoint; the peer sends with it, and the NIC drops anything else. Connection management is the caller's, as for the RoCE backend: it exchanges the endpoints and activates a link once the target reports the peer connected. A write that fails because the target has no address handle for the initiator yet (EFA status 13, 14 or 15) is re-posted for up to 1 s after the link's first post, each WQE at most once per 10 ms.

Known limitations: no target reconnect (a restarted initiator needs a restarted target), and a rejected record stops the whole target rather than one queue.
