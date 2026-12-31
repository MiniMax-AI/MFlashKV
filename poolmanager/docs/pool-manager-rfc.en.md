# RFC: KVCache Pool Manager Architecture

## 1. Background

This RFC focuses on the design of the **KVCache resource Pool Manager (Pool Manager/PM)**.

The GPU pool performs batched KVCache queries, reads, and writes directly against the storage pool. Pool Manager stays off this I/O critical path and is responsible only for resource management across the inference GPU server pool and the storage pool.

### Core Questions

Pool Manager needs to address two questions:

1. How can we keep the control plane from becoming a long-term bottleneck given a high-throughput data plane and technology evolution over the next 3–5 years?
2. How can we provide a simple, strongly specified communication and integration scheme with server-initiated one-way broadcasts for internally controlled GPU and storage pools, while isolating client dependencies from the host when embedded in C++/CUDA inference processes?

---

## 2. Goals and Non-Goals

### 2.1 Goals
* **Maximum control-plane performance and long-term headroom**: sub-millisecond P99 latency, hundreds of thousands of QPS per core, zero lock contention, and millisecond cluster-wide broadcasts, leaving sufficient headroom for data-plane evolution over the next 3–5 years and avoiding a near-term rewrite caused by control-plane bottlenecks.
* **Strong contracts and continuous evolution**: highly cohesive business logic, strong type validation, and long-term forward and backward compatibility to support rapid, safe iteration of metadata capabilities.
* **Low-intrusion integration with inference processes**: provide a dependency-isolated KVCache Client for C++/CUDA inference engines in the GPU pool, minimizing its impact on host inference processes.

### 2.2 Non-Goals
* Pool Manager does **not** handle fine-grained small-block prefix hash lookups, maintain a global RadixTree, or forward any synchronous data-plane I/O.

### 2.3 Design Principles
Four principles guide all technology choices and implementation decisions in this RFC:
1. **Simple**: minimize protocol-stack and state-machine complexity through a single multiplexed persistent connection, a fixed-size 12-byte header, and full-snapshot pushes, while eliminating HTTP/2 and heavyweight microservice layers that internal services do not need.
2. **Consistent**: maintain a single source of truth, with all business contracts centralized in `.proto` files.
3. **AI-Friendly**: keep business logic highly cohesive (the `.proto` files provide a complete overview), the core communication layer compact and manageable (~200 lines), and component boundaries clear, enabling a rapid workflow of AI generation → compilation feedback → AI audit.
4. **Statically Verifiable**: reject weakly typed conventions without schemas, such as HTTP Metadata, and rely throughout on strong Protobuf contracts.

---

## 3. System Architecture and Collaboration Model

```mermaid
flowchart TD
    PM["Pool Manager"]
    GPU["GPU Pool (KVCache Client)"]
    Stor["Storage Pool"]

    GPU -->|"Client-initiated Pull (fetch configuration / allocate or release extents / heartbeat)"| PM
    PM -->|"Server Push (topology changes / static prefix broadcasts)"| GPU
    Stor -->|"Node registration / heartbeat reports"| PM
    GPU <-->|"Batched KVCache queries / reads / writes (direct)"| Stor
```

* **Pool Manager**: connects to both the GPU pool and the storage pool, maintaining the current topology and each Owner's extents, lease, and reclamation. A 2P2D conversation has four independent Owners (`P0`, `P1`, `D0`, `D1`). Each Owner preallocates in batches and consumes locally. The conversation ID is not an allocation key. PM receives storage-node registrations and heartbeats and pushes topology changes to the GPU pool.
* **GPU Pool (KVCache Client)**: interacts with Pool Manager through **client-initiated Pull** (fetching configuration, allocating or releasing space, and heartbeat reconciliation) and **server-initiated Push** (receiving topology and public-prefix updates). The data plane performs batched KVCache queries, reads, and writes directly against the storage pool, with zero PM RPCs throughout the data path.
* **Storage Pool**: stores massive volumes of historical KV data. Its only interactions with Pool Manager are **registration and periodic heartbeat reports** for membership discovery and fault eviction. On the data plane, it directly serves batched requests from the GPU pool.

---

## 4. Key Pool Manager Design Decisions

### Decision 1: Performance Positioning—Build a High-Performance Core Component with 3–5 Years of Data-Plane Headroom
* **Alternative**: quickly assemble a conventional, low-speed CRUD microservice using generic HTTP/gRPC and a conventional database.
* **Our choice**: design Pool Manager as a high-performance core component with **sub-millisecond P99 latency, hundreds of thousands of QPS per core, zero lock contention, and millisecond broadcasts**.
* **Rationale**:
  1. **An extremely fast data plane raises control-plane performance requirements**: although Pool Manager is not on the per-layer I/O critical path, direct data-plane throughput is extremely high (tens to hundreds of GB/s and tens of millions of IOPS), proportionally increasing the turnover of logical extents, session lifecycle management, and the convergence rate required for fault eviction. Once the control plane incurs tens of milliseconds of tail latency or delayed broadcasts, it immediately backpressures the high-speed GPU inference pipeline (Amdahl's law).
  2. **Reserve 3–5 years of headroom for rapid technological change and avoid a near-term rewrite**: hardware interconnects, storage-media bandwidth, and Agent concurrency in AI infrastructure will continue to advance rapidly over the next 3–5 years. Reserving two orders of magnitude of control-plane performance headroom ensures that Pool Manager will not require a complete rewrite as the data plane becomes faster. This is the premise for all subsequent decisions.

---

### Decision 2: RDMA + Protobuf
* **Alternatives**: gRPC (HTTP/2 + Protobuf), or a hand-written raw-binary/JSON protocol.
* **Our choice**: use **RDMA/TCP + a custom RPC header** for transport, and **Protobuf** for all business payloads.
* **Why Protobuf**:
  * **Highly cohesive and clear business logic without requiring readers to inspect implementation details**: a single `.proto` file fully describes all business entities, interface contracts, and evolution boundaries. Engineering reviews, cross-team alignment, and AI audits can understand the complete business logic from the `.proto` file alone, without searching through codecs or network I/O code for implicit fields. Protobuf also naturally supports forward and backward compatibility and compile-time strong type validation.
* **Why not gRPC (including HTTP Metadata)**:
  1. **The HTTP/2 protocol layer provides little value for internal services**: clients and servers are fully controlled internal components that require neither public gateways nor compatibility with heterogeneous browsers. HTTP/2's HPACK header compression, stream state machines, multiple layers of frame encapsulation, and complex dependency tree add overhead and troubleshooting costs without practical benefits.
  2. **Avoid splitting business logic between `.proto` and HTTP Metadata, which lacks strong contracts**: gRPC provides two channels, HTTP Headers (Metadata) and the Protobuf Body. Business logic such as version numbers, node identities, error details, and routing tags can become fragmented between the `.proto` file and code that reads and writes HTTP headers, undermining cohesion. Moreover, **HTTP Metadata is fundamentally a schema-free, weakly typed string key-value mechanism**. Compared with Protobuf, it lacks strong type validation, field-number governance, and compile-time contracts. This design consolidates everything into a **12-byte transport-only header + 100% of business logic defined by strong `.proto` contracts**.
  3. **No native Server → Client one-way broadcast mechanism**: Pool Manager relies heavily on cluster-wide proactive pushes for events such as EBOF drive-failure eviction and hot updates to static public prefixes. gRPC uses a client-initiated RPC model, so broadcasts require additional long-lived Server-Streaming channels. Reconnecting broken streams, isolating slow nodes, and managing a lifecycle separate from Unary RPCs are cumbersome. With a custom persistent connection, `req_id == 0` is sufficient to natively support one-way server broadcasts on the **same multiplexed connection**.
  4. **Standard gRPC transports cannot directly reuse native RDMA**: standard gRPC implementations are typically bound to HTTP/2 over TCP and cannot directly use native `libibverbs` RDMA messaging channels. With a minimal fixed-size frame header (12-byte Header + Protobuf Payload), TCP and RDMA can share the same frame format and business protocol. Switching to RDMA (Verbs Send/Recv / SRQ) requires replacing the transport layer and separately implementing connection management, memory registration, send/receive buffers, and completion handling, while avoiding a business-protocol rewrite when the transport changes.

---

### Decision 3: Combine Push and Pull
* **Alternatives**: periodic polling only (high latency), or incremental pushes (complex state machines prone to reordering and loss).
* **Our choice**: non-blockingly broadcast **full `ClusterConfig` snapshots** using `req_id == 0` whenever changes occur; include `server_config_version` in periodic heartbeat `PingResp` messages for eventual-consistency reconciliation. `config_version` must be persisted and remain globally monotonically increasing across service restarts and leader failovers. If version ordering cannot be determined or the client state is suspect, the client directly fetches a full snapshot.
* **Rationale**:
  1. **Manageable full-snapshot size**: the combined SSD topology, StripeGroups, and static public prefixes are small (KBs to MBs). Pushing full snapshots eliminates classic distributed-system bugs involving out-of-order incremental patches, missed updates, and divergent state machines.
  2. **Slow nodes do not stall the cluster**: broadcasts use non-blocking `try_send`, so a failed push to one faulty or slow node does not affect other healthy nodes. A node that misses a snapshot automatically catches up to the full latest snapshot after reconnecting or during the next heartbeat cycle when it finds `server_config_version > local_config_version`.

---

### Decision 4: Implement in Rust
* **Alternatives**: C++20 or Go.
* **Our choice**: implement both the core server and the client communication kernel in **Rust**.
* **Rationale**:
  1. **A mature stackless-coroutine async ecosystem**: `async/await` provides mature, zero-cost stackless coroutines that readily support massive numbers of connections and highly concurrent multiplexing over a single connection. By comparison, C++20 coroutines lack a standardized runtime and ecosystem, making them substantially more expensive to adopt.
  2. **Fast AI auditing and assisted development**: a rigorous static type system and strong schemas (Protobuf + Rust structs), together with compile-time end-to-end refactoring checks, allow compiler-driven validation loops for AI-generated code, refactoring, and reviews. Both human reviewers and AI can focus on business state machines and protocols instead of spending effort finding hidden pointer and out-of-bounds memory issues.
  3. **RDMA zero-copy support**: direct sends and receives using memory preregistered with RDMA Verbs avoid redundant copies between kernel space and user space, reducing control-plane communication latency.

---

### Decision 5: Policy Cohesive Inside the Server
* **Alternative**: decouple policy from mechanism by splitting out an external inspection process (similar to an external Kubernetes Controller) that scans state over paginated RPCs and submits version-guarded conditional deletes (CAS).
* **Our choice**: put **cohesion and simplicity first, decoupling second**—keep lease management and space reclamation cohesive inside the Pool Manager server process, without splitting out an external policy binary or exposing internal state-scanning and optimistic-CAS RPCs.
* **Rationale**:
  1. **Avoid self-inflicted cross-process races and protocol bloat**: inside the server state machine, expiry checks and resource reclamation are naturally atomic; moving them out of process forces paginated reads, revision tracking, and conditional-delete protocols just to repair cross-process TOCTOU gaps, adding interface and operational complexity.
  2. **A dedicated internal component need not pay generic platform extensibility tax**: Pool Manager has well-defined, internally controlled reclamation semantics; evolving them in-process is far simpler and safer than coordinating across separate binaries and RPC contracts.
