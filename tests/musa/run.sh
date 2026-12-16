#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
MUSA=${MUSA:-/usr/local/musa}
out=${BUILD:-$(mktemp -d)}
make musa-local BUILD="$out" MUSA="$MUSA"
cxx=("${CXX:-g++}" -std=c++17 -O2 -I. -Iinclude -I"$MUSA/include")
"${cxx[@]}" tests/musa/scheduler.cc -o "$out/scheduler"
timeout 10 "$out/scheduler"
wrap=()
for fn in musaSetDevice musaDeviceSynchronize musaGetDeviceProperties_v2 musaMalloc musaFree __musaPushCallConfiguration musaGetLastError musaStreamSynchronize musaMemcpy fopen open close ioctl; do
    wrap+=("-Wl,--wrap=$fn")
done
libs=("$out/musa-local/libmflashkv_musa.a" -L"$MUSA/lib" -Wl,-rpath,"$MUSA/lib" -lmusart -lmusa)
"${cxx[@]}" tests/musa/partial.cc "${wrap[@]}" "${libs[@]}" -o "$out/partial"
timeout 10 "$out/partial"
if [[ ${1:-} == --gpu ]]; then
    "${cxx[@]}" tests/musa/local_replay.cc "${libs[@]}" -pthread -o "$out/local_replay"
    timeout 240 "$out/local_replay"
fi
