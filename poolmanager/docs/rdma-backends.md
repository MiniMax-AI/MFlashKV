# Rust and C RDMA in the three-node Pool Manager

Rust reached **7.28 million single-item calls/s**, 2.85% above C in the concurrency sweep.
C led on single-threaded calls, 64-item throughput and most fixed-rate tails.
During rolling process crashes both completed every scheduled call. Rust had fewer retries and lower P99.9 in that trial.

## What changed

[pm-rdma](../rdma/) now owns both transports. Build the client and server with the same feature and relink
[bench_ffi](../client/bench/bench_ffi.cc) against the corresponding static library for each run.

| Cargo feature | Client UD and Raft RC implementation |
|---|---|
| `rdma-ibverbs` | [Rust](../rdma/src/verbs.rs) using the pinned [ibverbs dependency](../rdma/Cargo.toml) |
| `rdma` | [C](../rdma/csrc/) through the [Rust FFI adapter](../rdma/src/ffi.rs) |

Both use libibverbs. The Rust RC send queue hands the first frame directly to an idle
transmitter and reuses a deque for bursts. A 64-byte-aligned signal separates the
poller's state from the frame queue. Publishing work changes the phase before the poller
can park, or signals its eventfd if already parked. UD reactors publish ready work and
recheck it before sleeping. The [build and tracing guide](../README.md) covers hardware
tests and optional OpenTelemetry SDK export to the [Collector](otel-collector.yaml).

## Test design

The [tested revision](https://github.com/bistack/MFlashKV/commit/a09b2da567fb71304ea0862bb0f0cee365603eff)
ran on Cluster B from the [TCP and RDMA report](benchmark-and-ha-report.en.md).
These runs compare two RDMA backends on the same PM code and CPU budget.
Each call traversed the client, UD, strong-mode allocation, Raft quorum replication
over RC, apply and response. Both ends used the same backend in each run.

- Three Xeon Gold 6348 hosts with 25 GbE ConnectX-5, MTU 1024, GID 3 and 130 µs polling.
  Each shared host ran one server on logical CPUs 0–31 with 16 workers, 6 UD reactors,
  6 Raft workers, 16 shards and 16 stripe groups. Both used automatic batching,
  a 4,096-request limit and two in-flight commits per shard.
- Performance runs used an in-memory WAL and disabled OpenTelemetry. Async runs used
  eight client processes per host on CPUs 32–55, each with one connection and two I/O workers.
  Each process had a distinct node ID. Session names could repeat across processes.
- **Paired values are Rust / C.** QPS counts successful client calls per second across
  participating processes. Each item requests one extent. A 64-item call counts once
  even if it spans several shards. Latency is in **µs** unless marked otherwise.
  Percentiles use pooled 1 µs histograms of successful calls. Errors and missed targets
  are reported separately. Each performance window followed a one-second warm-up.

## Single-threaded synchronous calls

One issuing thread on one host at a time, one item per call, three 5-second runs per host.
All three servers remained active. The rows are independent measurements.

| Client host | QPS | P50 | P95 | P99 | P99.9 |
|---|---:|---:|---:|---:|---:|
| .14 | 14,917 / 16,207 | 65 / 62 | 83 / 69 | 89 / 74 | 102 / 85 |
| .15 | 14,902 / 16,100 | 64 / 62 | 84 / 68 | 91 / 74 | 104 / 85 |
| .16 | 15,775 / 16,673 | 61 / 60 | 82 / 67 | 89 / 72 | 102 / 82 |

## Unpaced async calls

Selected points from the concurrency sweep. Each row uses the same in-flight limit per
process for both backends. The single-item rows ran for 6 seconds and the 64-item row
for 5 seconds. Only calls begun and completed within the window contribute. These
short peaks do not establish sustained capacity.

| Items | In flight | QPS | P50 | P95 | P99 | P99.9 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,024 | 7,229,780 / 7,032,620 | 3,188 / 3,281 | 5,071 / 5,192 | 6,143 / 6,248 | 7,912 / 8,240 |
| 1 | 2,048 | 7,276,808 / 7,075,297 | 6,194 / 6,392 | 10,014 / 10,259 | 12,163 / 12,330 | 16,892 / 17,612 |
| 1 | 4,096 | 6,793,522 / 6,529,517 | 11,007 / 12,043 | 26,769 / 28,704 | 66,034 / 42,415 | 429,350 / 473,323 |
| 64 | 64 | 145,011 / 154,735 | 10,539 / 9,844 | 13,715 / 12,680 | 15,183 / 14,400 | 16,884 / 20,212 |

At 1,024 in flight, both retained over 99% of their single-item peak with less than
half the P99.9 at 2,048. At 2,048, every call taking at least 20 ms came from clients
on .16. That host's P99.9 reached 438.346 / 456.120 ms while .14 and .15 stayed
below 15 ms. Cluster P99.99 reached 585.346 / 583.383 ms. Client location alone
does not identify the cause.

### Overload and recovery

During a longer sequence of increasing loads, 64 items and 256 in flight yielded
**8,840 / 76,352 QPS**, **12,288 / 0 errors** and **1,929,989 / 0 retries**.
The last Rust samples showed 2, 3 and 4 leaders across the three nodes, totaling 9 for 16 shards.
The samples were asynchronous. They do not establish the duration or cause of the drop.

A fresh cluster per backend then ran three consecutive stages. Clients restarted between
stages while servers stayed up. Neither backend returned terminal errors in this drill.
The different load history leaves the earlier failure unresolved.

| Stage | In flight | QPS | P50 | P95 | P99 | P99.9 |
|---|---:|---:|---:|---:|---:|---:|
| Initial, 4 s | 32 | 157,686 / 163,242 | 4,809 / 4,652 | 6,125 / 5,981 | 7,223 / 6,789 | 12,482 / 9,210 |
| Overload, 6 s | 256 | 92,182 / 89,272 | 63,226 / 63,759 | 86,508 / 89,257 | 96,121 / 96,098 | 106,939 / 112,821 |
| Recovery, 5 s | 32 | 155,587 / 146,638 | 4,886 / 5,094 | 6,018 / 7,014 | 6,841 / 8,426 | 10,214 / 11,685 |

## Fixed cluster request rates

The first six rows pool three 5-second runs per target. The last row is an independent
12-second retest. Both backends met the stated rates in these rows. Each process allowed
1,024 single-item or 512 multi-item calls in flight. Latency starts at the scheduled
send time, including waits for an available slot.

| Items | Target QPS | P50 | P95 | P99 | P99.9 |
|---|---:|---:|---:|---:|---:|
| 1 | 1,200,000 | 228 / 199 | 337 / 305 | 413 / 390 | 1,855 / 10,689 |
| 1 | 2,400,000 | 357 / 310 | 691 / 534 | 3,884 / 787 | 13,379 / 10,480 |
| 1 | 3,600,000 | 544 / 519 | 1,542 / 1,322 | 3,625 / 3,598 | 17,385 / 12,812 |
| 64 | 16,000 | 917 / 905 | 996 / 949 | 1,075 / 981 | 5,625 / 1,621 |
| 64 | 20,000 | 901 / 847 | 1,003 / 944 | 1,055 / 972 | 3,221 / 3,127 |
| 64 | 60,000 | 632 / 474 | 1,136 / 675 | 1,802 / 1,013 | 9,917 / 6,326 |
| 64 | 96,000 | 1,285 / 1,101 | 4,295 / 3,309 | 7,959 / 5,375 | 13,313 / 8,689 |

**Original 96,000 QPS series.** Rust reached 96,000, 96,000 and 72,765 QPS.
C reached 96,000 in all three windows. In the third Rust window, 116,175 of 480,000
scheduled calls were missing and P99.9 reached 1,426,839 µs despite zero terminal
errors. Pooled over all three windows, achieved QPS was 88,255 / 96,000 and P99.9
was 1,417,127 / 16,361 µs at those unequal rates. The retest above completed
1,152,000 calls per backend on fresh clusters.

## Availability and allocation checks

Separate strong-mode clusters used persistent WALs with `--wal-sync data` and
`--snapshot-logs 500`. During 23 seconds at 6,000 calls/s with four items per call,
the test killed each server process in turn, waited about two seconds and restarted
it from its own data directory before proceeding to the next node.

| Rolling crash metric | Rust | C |
|---|---:|---:|
| Completed calls | 138,000 | 138,000 |
| Terminal errors | 0 | 0 |
| Client retries | 50,063 | 157,923 |
| P99.9 (ms) | 533.232 | 967.345 |
| Longest gap between successes on any one client (ms) | 528.03 | 551.45 |

Retries count attempts and can include warm-up. A gap on one client does
not measure a cluster-wide outage.

- **Quorum loss.** With two servers down, new clients could not initialize on the
  survivor. In a separate trial, an already connected client on the survivor saw
  zero successes and eight errors per backend over three seconds. After both nodes
  returned, a new client completed 2,645 / 3,536 calls in two seconds without errors.
- **Recovery.** In the rolling-test cluster, restoring a second node allowed 12,000
  successful calls per backend. Restoring the third yielded another 24,000.
  After killing and restarting all three processes, each node restored 16 snapshots
  and each backend completed another 24,000 calls.
- **Uniqueness.** Across baseline, rolling crashes, two-node recovery, three-node
  recovery and full restart, each backend returned 888,000 extents in 16 stripe groups.
  There were zero duplicate `(stripe_group_id, base_stripe_idx)` pairs among successful
  timed calls. The separate connected-client trial is excluded.

The fault tests covered process crashes and restarts. Power loss and network partitions
were outside their scope. A single trial cannot establish a long-term availability rate.
