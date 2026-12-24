// PyTorch binding for the standalone CUDA PureLRU library.
#include <mflashkv/lru/cuda.hpp>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <climits>
#include <optional>
#include <vector>

namespace mc = mflashkv::cuda;

namespace {

void check(cudaError_t rc, const char* what) {
    TORCH_CHECK(rc == cudaSuccess, what, " failed: ", cudaGetErrorString(rc));
}

void check_ints(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kInt32, name, " must be int32");
    TORCH_CHECK(t.dim() == 1 && t.is_contiguous(), name, " must be a contiguous 1-D tensor");
}

__global__ void lookup_kernel(mc::LruView view, const int* keys, int n, int* slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        slots[i] = view[keys[i]];
}

class Lru {
public:
    Lru(int64_t num_keys, int64_t num_slots, int64_t device)
        : num_keys_(num_keys), num_slots_(num_slots), device_(device) {
        TORCH_CHECK(num_keys > 0 && num_keys <= INT_MAX, "num_keys out of range");
        TORCH_CHECK(num_slots > 0 && num_slots <= INT_MAX, "num_slots out of range");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
        check(mc::create_lru(&lru_, static_cast<int>(num_keys), static_cast<int>(num_slots)), "create_lru");
    }

    ~Lru() { close(); }

    void close() {
        if (!lru_)
            return;
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
        // Work queued on any stream may still reference the pool.
        (void)cudaDeviceSynchronize();
        (void)mc::destroy_lru(lru_);
        lru_ = nullptr;
    }

    void seed(const std::vector<int>& keys, std::optional<std::vector<int>> order) {
        TORCH_CHECK(lru_, "pool is closed");
        TORCH_CHECK(static_cast<int64_t>(keys.size()) <= num_slots_, "more seed keys than slots");
        if (order)
            TORCH_CHECK(static_cast<int64_t>(order->size()) == num_slots_, "order must cover every slot");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
        check(mc::seed_lru(lru_, keys.empty() ? nullptr : keys.data(), static_cast<int>(keys.size()),
                           order ? order->data() : nullptr),
              "seed_lru");
    }

    // Writes into caller-owned buffers so the call can be captured in a CUDA Graph.
    void access_out(const torch::Tensor& keys, const torch::Tensor& count, torch::Tensor slots,
                    torch::Tensor misses, std::optional<torch::Tensor> evicted) {
        TORCH_CHECK(lru_, "pool is closed");
        check_ints(keys, "keys");
        check_ints(count, "count");
        check_ints(slots, "slots");
        TORCH_CHECK(count.numel() == 1, "count must hold one element");
        TORCH_CHECK(misses.is_cuda() && misses.scalar_type() == torch::kBool && misses.is_contiguous(),
                    "misses must be a contiguous CUDA bool tensor");
        const int64_t capacity = keys.numel();
        TORCH_CHECK(slots.numel() >= capacity && misses.numel() >= capacity, "output buffers are too small");
        int* evicted_ptr = nullptr;
        if (evicted) {
            check_ints(*evicted, "evicted");
            TORCH_CHECK(evicted->numel() >= capacity, "evicted buffer is too small");
            evicted_ptr = evicted->data_ptr<int>();
        }
        TORCH_CHECK(keys.get_device() == device_, "keys are on a different GPU than the pool");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
        check(mc::access_lru(lru_, keys.data_ptr<int>(), count.data_ptr<int>(), static_cast<int>(capacity),
                             slots.data_ptr<int>(), misses.data_ptr<bool>(), evicted_ptr,
                             at::cuda::getCurrentCUDAStream(device_).stream()),
              "access_lru");
    }

    // Reads the directory without updating recency. Absent keys map to -1.
    torch::Tensor lookup(const torch::Tensor& keys) {
        TORCH_CHECK(lru_, "pool is closed");
        check_ints(keys, "keys");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
        auto slots = torch::empty_like(keys);
        const int n = static_cast<int>(keys.numel());
        if (n) {
            auto stream = at::cuda::getCurrentCUDAStream(device_).stream();
            lookup_kernel<<<(n + 255) / 256, 256, 0, stream>>>(mc::lru_view(lru_), keys.data_ptr<int>(), n,
                                                               slots.data_ptr<int>());
            check(cudaGetLastError(), "lookup");
        }
        return slots;
    }

    int64_t num_keys() const { return num_keys_; }
    int64_t num_slots() const { return num_slots_; }
    int64_t device() const { return device_; }

private:
    mc::PureLRU* lru_ = nullptr;
    int64_t num_keys_, num_slots_, device_;
};

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    py::class_<Lru>(m, "PureLRU")
        .def(py::init<int64_t, int64_t, int64_t>(), py::arg("num_keys"), py::arg("num_slots"), py::arg("device"))
        .def("seed", &Lru::seed, py::arg("keys"), py::arg("order") = py::none())
        .def("access_out", &Lru::access_out, py::arg("keys"), py::arg("count"), py::arg("slots"), py::arg("misses"),
             py::arg("evicted") = py::none())
        .def("lookup", &Lru::lookup, py::arg("keys"))
        .def("close", &Lru::close)
        .def_property_readonly("num_keys", &Lru::num_keys)
        .def_property_readonly("num_slots", &Lru::num_slots)
        .def_property_readonly("device", &Lru::device);
}
