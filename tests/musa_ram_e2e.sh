#!/usr/bin/env bash
# RAM only. Run from the repository root with one visible GPU.
set -eu
: "${1:?Usage: bash tests/musa_ram_e2e.sh LOCAL_HCA ROCE_V2_GID_INDEX}"
: "${2:?missing GID index}"
bin=${BUILD:-build/musa/mp_31}
dir=$(mktemp -d)
pid=
cleanup() {
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :; fi
    rm -f "$dir"/{oracle,target.bin,peer.bin,connected,*.tmp}
    rmdir "$dir"
}
trap cleanup EXIT
head -c 4096 /dev/urandom > "$dir/oracle"
"$bin/ram_target" "$dir" "$1" "$2" "$dir/oracle" &
pid=$!
"$bin/read" "$dir" "$1" "$2" 7 "$dir/oracle" --overwrite-one-scratch-block
wait "$pid"
pid=
cleanup
dir=$(mktemp -d)
head -c 4096 /dev/urandom > "$dir/oracle"
"$bin/ram_target" "$dir" "$1" "$2" "$dir/oracle" --graph &
pid=$!
"$bin/graph" "$dir" "$1" "$2" "$dir/oracle"
wait "$pid"
pid=
