#include <cuda_runtime.h>
#include <mflashkv/lru/cuda.hpp>
#include <mflashkv/batch.hpp>

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using mflashkv::IoCode;
using mflashkv::IoStatus;
using namespace mflashkv::cuda;

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void expect(bool value, const char* description) {
    if (!value) throw std::runtime_error(description);
}

struct Slot {
    int key = -1;
    uint64_t generation = 0;
    bool ready = false;
};
struct Ticket { int slot, key; uint64_t generation; };

Ticket observe(std::array<Slot, 2>& state, int slot, int key, bool miss) {
    auto& s = state.at(slot);
    if (miss || s.key != key) {
        s = {key, s.generation + 1, false};
    }
    return {slot, key, s.generation};
}

// Only call after the finish dependency succeeds, before reusing results.
// If payload writes could remain in flight, do NOT reassign the destination.
bool complete(std::array<Slot, 2>& state, Ticket ticket,
              const std::array<IoStatus, 2>& results) {
    auto& s = state.at(ticket.slot);
    if (s.key != ticket.key || s.generation != ticket.generation) return false;
    s.ready = results[0].code == IoCode::Success && results[1].code == IoCode::Success;
    return s.ready;
}
bool usable(const std::array<Slot, 2>& state, Ticket ticket) {
    const auto& s = state.at(ticket.slot);
    return s.key == ticket.key && s.generation == ticket.generation && s.ready;
}

// This example uses a real PureLRU pool, but a mock transport. The statuses
// emulate two pages per KV entry; no SSD is opened or modified.
struct Access {
    int slot[2];
    bool miss[2];
};

int main() {
    PureLRU* lru = nullptr;
    check(create_lru(&lru, 8, 2));
    int* keys = nullptr; int* count = nullptr; int* slots = nullptr;
    bool* misses = nullptr;
    check(cudaMalloc(&keys, 2*sizeof(int)));
    check(cudaMalloc(&count, sizeof(int)));
    check(cudaMalloc(&slots, 2*sizeof(int)));
    check(cudaMalloc(&misses, 2*sizeof(bool)));
    auto access = [&](std::array<int,2> k, int n) {
        Access out{};
        check(cudaMemcpy(keys,k.data(),n*sizeof(int),cudaMemcpyHostToDevice));
        check(cudaMemcpy(count,&n,sizeof(int),cudaMemcpyHostToDevice));
        check(access_lru(lru, keys,count,2,slots,misses,nullptr,nullptr));
        check(cudaStreamSynchronize(nullptr));
        check(cudaMemcpy(out.slot,slots,n*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(out.miss,misses,n*sizeof(bool),cudaMemcpyDeviceToHost));
        return out;
    };

    std::array<Slot,2> state{};
    const std::array<IoStatus,2> ok{{{IoCode::Success},{IoCode::Success}}};
    const std::array<IoStatus,2> failed{{{IoCode::Success},{IoCode::NvmeError}}};
    const std::array<IoStatus,2> unfinished{{{IoCode::Success},{IoCode::NotCompleted}}};

    auto first=access({1,2},2);
    expect(first.miss[0] && first.miss[1],"both initially miss");
    auto a=observe(state,first.slot[0],1,first.miss[0]);
    auto b=observe(state,first.slot[1],2,first.miss[1]);
    expect(!complete(state,a,failed),"partial failure stays invalid");
    expect(complete(state,b,ok),"successful fill is usable");
    expect(!usable(state,a) && usable(state,b),"only B may be consumed");

    auto lookup=access({1,0},1);
    expect(!lookup.miss[0] && lookup.slot[0]==a.slot,"reservation is an LRU hit");
    auto retry=observe(state,lookup.slot[0],1,lookup.miss[0]);
    expect(!usable(state,retry),"directory hit is not a ready payload");
    expect(!complete(state,retry,unfinished),"retry not completed");
    const std::array<IoStatus,2> transport_error{{{IoCode::Success},{IoCode::TransportError}}};
    expect(!complete(state,retry,transport_error),"transport failure stays invalid");
    const std::array<IoStatus,2> pending{{{IoCode::Success},{IoCode::Pending}}};
    expect(!complete(state,retry,pending),"pending is not success");
    expect(complete(state,retry,ok) && usable(state,retry),"retry succeeds");

    // Touch B so A is least recent, then evict A after transfers are drained.
    auto touch=access({2,0},1);
    expect(!touch.miss[0],"B remains cached");
    auto replacement=access({3,0},1);
    expect(replacement.miss[0] && replacement.slot[0]==a.slot,"C replaces A");
    auto c=observe(state,replacement.slot[0],3,replacement.miss[0]);
    expect(!usable(state,c),"new reservation invalidates old ready state");
    expect(!complete(state,retry,ok),"late metadata completion cannot publish C");
    expect(!usable(state,c) && !usable(state,retry),"old ticket cannot be consumed");
    expect(complete(state,c,ok) && usable(state,c),"C becomes ready");
    expect(usable(state,b),"B remains valid");

    check(destroy_lru(lru));
    check(cudaFree(misses)); check(cudaFree(slots)); check(cudaFree(count)); check(cudaFree(keys));
    std::cout << "PASS: partial failure, reserved hit, retry, eviction, stale completion\n";
}
