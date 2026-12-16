#!/usr/bin/env bash
# 专用离线 SSD：设置 HBM 为 target_hbm 路径启用显存，否则使用 DRAM。
# WRITE_BLOCK 必须位于备份区域内；每次读写重新加载模块。
set -euo pipefail
: "${KO:?set KO to mflashkv_target.ko}" "${CTL:?set CTL to target_ctl}" "${READ:?set READ to the RoCE read example}"
bdf=0000:65:00.0
p=/sys/bus/pci/devices/$bdf
dev=/dev/nvme3n1
first=1048576
count=4096
BLOCKS=${BLOCKS:-1048576}
QDEPTH=${QDEPTH:-256}
QCOUNT=${QCOUNT:-4}
check() {
    test "$(realpath /sys/block/nvme3n1)" = "$(realpath "$p")/nvme/nvme3/nvme3n1"
    test "$(xargs </sys/class/nvme/nvme3/serial)" = 1003006062591700CT
    test "$(blockdev --getss "$dev")" = 4096
    test -z "$(ls -A /sys/block/nvme3n1/holders)$(wipefs -n "$dev")$(lsblk -nr -o MOUNTPOINT "$dev")"
    test "$(lsblk -nr -o NAME "$dev")" = nvme3n1
    if fuser "$dev" /dev/nvme3; then exit 1; fi
}
readback() { dd if="$dev" iflag=direct bs=4096 skip=$first count=$count status=none; }
hbm=0
if [[ -n ${HBM:-} ]]; then test -x "$HBM"; hbm=1; fi
if [[ -n ${WRITE_BLOCK:-} ]]; then
    [[ $WRITE_BLOCK =~ ^[1-9][0-9]{0,8}$ ]]
    ((WRITE_BLOCK >= first && WRITE_BLOCK < first + count))
    test -x "${WRITE:?}"
fi
test ! -d /sys/module/mflashkv_target
check
orig=$(mktemp)
echo "backup=$orig"
run=$(mktemp -d)
readback > "$orig"
test "$(stat -c %s "$orig")" = $((count * 4096))
client=0
loaded=0
owner=0
stop_target() {
    if ((owner)); then
        kill -TERM "$owner" 2>/dev/null || :
        local pid=$owner
        owner=0
        wait "$pid" || { "$CTL" stop 0; return 1; }
    else
        "$CTL" stop 0
    fi
}
cleanup() {
    status=$?
    trap - EXIT
    if ((client)); then kill "$client" 2>/dev/null || :; wait "$client" || :; fi
    if ((loaded)); then
        stop_target || status=1
        rmmod mflashkv_target || { echo 'module busy: target stop incomplete; not forcing removal' >&2; exit 9; }
    fi
    if ! test -L "$p/driver"; then echo "$bdf" >/sys/bus/pci/drivers/nvme/bind; fi
    udevadm settle
    for i in {1..20}; do test -b "$dev" && break; sleep .25; done
    check
    if ! readback | cmp -s "$orig" -; then
        dd if="$orig" of="$dev" bs=4096 seek=$first count=$count oflag=direct status=none conv=fsync
        readback | cmp "$orig" -
        echo 'region differed after the run; restored'
    fi
    echo "RESTORED NVMe driver; 16 MiB region verified (logs in $run)"
    unlink "$orig"
    exit $status
}
trap cleanup EXIT
failed=0
# One prepare/connect session per module load. op is the example name (read or write);
# input is the example's INPUT_FILE for a write.
once() { # op block input
    local op=$1 block=$2 input=${3:-} rc=0
    i=$((i + 1)); qid=$(( (i - 1) % QCOUNT + 1 ))
    check
    echo "$bdf" >/sys/bus/pci/drivers/nvme/unbind
    insmod "$KO" hbm=$hbm bdfs=$bdf serials=1003006062591700CT hca=mlx5_0 gid_index=3 queue_count=$QCOUNT queue_depth=$QDEPTH
    loaded=1
    udevadm settle
    for j in {1..20}; do test -c /dev/mflashkv_target && break; sleep .25; done
    test -c /dev/mflashkv_target
    rm -f "$run/in" "$run/peer.bin" "$run/block.bin" "$run/target.bin" # prepare creates target.bin
    if ((hbm)); then
        MUSA_VISIBLE_DEVICES=1 "$HBM" 0 0 "$qid" >"$run/owner.log" 2>&1 &
        owner=$!
        for j in {1..80}; do
            grep -q '^HBM READY:' "$run/owner.log" && break
            kill -0 "$owner" 2>/dev/null || break
            sleep .25
        done
        cat "$run/owner.log"
        grep -q '^HBM READY:' "$run/owner.log"
    fi
    "$CTL" prepare 0 "$qid" "$run/target.bin" | tee "$run/prepare.log"
    if ((hbm)); then grep -q 'buffer=hbm ' "$run/prepare.log"; fi
    mkfifo "$run/in"
    if test "$op" = write; then
        MUSA_VISIBLE_DEVICES=1 timeout 60 "${WRITE:?set WRITE to the RoCE write example}" "$run" 0 mlx5_0 3 "$block" "$input" <"$run/in" >"$run/client.log" 2>&1 &
    else
        MUSA_VISIBLE_DEVICES=1 timeout 60 "$READ" "$run" 0 mlx5_0 3 "$block" <"$run/in" >"$run/client.log" 2>&1 &
    fi
    client=$!
    exec 3>"$run/in"
    for j in {1..40}; do test -s "$run/peer.bin" && break; sleep .25; done
    if ! test -s "$run/peer.bin"; then
        echo "FAILED op=$op block=$block: client produced no peer.bin"
        failed=1
    else
        "$CTL" connect 0 "$qid" "$run/peer.bin"
        "$CTL" query 0 "$qid"
        echo >&3 # the client waits for the target acknowledgement
        exec 3>&-
        if wait "$client"; then
            if test "$op" = read; then
                if test -f "$run/payload.bin" && test "$block" = "${WRITE_BLOCK:-}"; then
                    cp "$run/payload.bin" "$run/expect.bin" # the block written above; the backup stays untouched
                else
                    dd if="$orig" of="$run/expect.bin" bs=4096 skip=$((block - first)) count=1 status=none
                fi
                if cmp "$run/block.bin" "$run/expect.bin"; then echo "PASS target read block=$block"; else echo "FAILED read block=$block: data differs"; failed=1; fi
            else
                echo "PASS target write block=$block"
            fi
        else
            echo "FAILED op=$op block=$block: client exit $?"; failed=1
            exec 3>&- || :
        fi
    fi
    cat "$run/client.log" || :
    exec 3>&- || :
    wait "$client" 2>/dev/null || :
    client=0
    stop_target
    rmmod mflashkv_target
    loaded=0
    if ! test -L "$p/driver"; then echo "$bdf" >/sys/bus/pci/drivers/nvme/bind; fi
    udevadm settle
    for j in {1..20}; do test -b "$dev" && break; sleep .25; done
}
i=0
for block in $BLOCKS; do once read "$block"; done
if test -n "${WRITE_BLOCK:-}"; then # write inside the backup region, then read it back through the target
    head -c 4096 /dev/urandom >"$run/payload.bin"
    once write "$WRITE_BLOCK" "$run/payload.bin"
    once read "$WRITE_BLOCK"
fi
test "$failed" = 0
