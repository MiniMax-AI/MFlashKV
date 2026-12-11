# Host tests

Run `make test` from the repository root with a C++17 compiler. The suites run on the CPU; they need no CANN, NPU, CUDA or SSD. To run just one suite, use `make -C tests nvme`, `queue_host` or `queue_protocol`.

Test paths mirror the production source: `include/mflashkv/nvme.hpp` maps to `tests/include/mflashkv/nvme_test.cc`, and `src/ascend/queue_host.cc` and `queue_protocol.hpp` map to `tests/src/ascend/`.

The protocol tests call the production submit/finish functions. An in-memory transport copies pages and returns completions out of order, or fails selected operations. This checks command generation, request results and link reuse, not hardware DMA ordering. SDK endpoint import, HCCP/URMA connection setup and AIV execution require separate tests. CUDA-specific and kernel target tests are outside this suite.
