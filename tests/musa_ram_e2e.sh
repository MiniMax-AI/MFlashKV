#!/usr/bin/env bash
# RAM only. Run from the repository root with one visible GPU.
set -eu
: "${1:?Usage: bash tests/musa_ram_e2e.sh LOCAL_HCA ROCE_V2_GID_INDEX}"
: "${2:?missing GID index}"
bin=${BUILD:-build/musa/mp_31}
dir=
pids=()
cleanup() {
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || :; wait "$p" 2>/dev/null || :; done
    pids=()
    if [[ -n "$dir" ]]; then
        for d in "$dir" "$dir/b"; do
            rm -f "$d"/{oracle,target.bin,peer.bin,connected,plan,peer.log} "$d"/*.tmp
            rmdir "$d" 2>/dev/null || :
        done
    fi
}
trap cleanup EXIT
dir=$(mktemp -d)
head -c 4096 /dev/urandom > "$dir/oracle"
"$bin/ram_target" "$dir" "$1" "$2" "$dir/oracle" &
pids=($!)
"$bin/read" "$dir" "$1" "$2" 7 "$dir/oracle" --overwrite-one-scratch-block
wait "${pids[0]}"
cleanup
dir=$(mktemp -d)
head -c 4096 /dev/urandom > "$dir/oracle"
"$bin/ram_target" "$dir" "$1" "$2" "$dir/oracle" --graph &
pids=($!)
"$bin/graph" "$dir" "$1" "$2" "$dir/oracle"
wait "${pids[0]}"
cleanup
# 37 blocks starting at a nonzero block, across two payload registrations with guarded pages.
dir=$(mktemp -d)
head -c $((4096 * 37)) /dev/urandom > "$dir/oracle"
"$bin/ram_target" "$dir" "$1" "$2" "$dir/oracle" --read-blocks 37 4096 &
pids=($!)
"$bin/read" "$dir" "$1" "$2" 4096 "$dir/oracle" --read-count 37
wait "${pids[0]}"
cleanup
# Scale stages against scripted RAM peers (examples/musa/scale.cc): mixed
# registrations, two queue depths in one launch, Fused and Pipelined, injected
# faults and refused options.
for stage in mixed depths nvme qid dupcid ackfail ackfailf mwackfail stop rejects; do
    dir=$(mktemp -d)
    head -c $((32 * 4096)) /dev/urandom > "$dir/oracle"
    depth=2048
    if [[ $stage == depths ]]; then depth=256; fi
    if [[ $stage != rejects ]]; then
        "$bin/ram_target" "$dir" "$1" "$2" "$dir/oracle" --script "$depth" > "$dir/peer.log" 2>&1 &
        pids+=($!)
    fi
    if [[ $stage == depths ]]; then
        mkdir "$dir/b"
        cp "$dir/oracle" "$dir/b/oracle"
        "$bin/ram_target" "$dir/b" "$1" "$2" "$dir/b/oracle" --script 512 > "$dir/b/peer.log" 2>&1 &
        pids+=($!)
    fi
    "$bin/scale" "$stage" "$dir" "$1" "$2" "$dir/oracle"
    for p in "${pids[@]}"; do wait "$p"; done
    echo "ram e2e: scale $stage passed"
    cleanup
done
