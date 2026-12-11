#!/usr/bin/env python3
"""Performance gate for the MUSA port: compares perf runs with the recorded baseline.

    python3 tests/musa_perf_compare.py 256=ram_d256.csv 2048=ram_d2048.csv
    python3 tests/musa_perf_compare.py --update 256=ram_d256.csv 2048=ram_d2048.csv   # rewrite the baseline

Each argument is DEPTH=FILE, a CSV printed by examples/musa/perf.cc (RAM peer or SSD). A
baseline is only meaningful for runs made on the machine named in its header, back to back
with the candidate run: at least three runs, the median taken.

Reported, in this order:
  correctness  batches that did not succeed (non_success, payload_ok); their timing is not judged
  validity     the memset control rows of a run far above the baseline make that run INVALID
  structure    CPU time inside the launch calls must not grow with the batch size;
               RDMA operations per batch must not exceed the baseline;
               graph minus eager latency stays under a bound; Fused is not slower than Pipelined
  regression   median wall time and process CPU time per configuration within --tolerance
  reference    ratio to the paper's CUDA cost (63 us + 2.14 us per page) and to the CPU
               O_DIRECT baseline; informational only

By default everything is only reported and the exit status is 0. With --strict the exit status
is 1 on a correctness failure, an invalid run, a structural violation or a regression.
Run it for changes under src/musa, include/mflashkv/musa.hpp and target/mflashkv_target.c.
"""
import argparse
import os
import sys

PERF_COLUMNS = ("count op peer policy path samples wall_min wall_med wall_p99 cpu_min cpu_med cpu_p99 proc_cpu "
                "rdma_ops cq_reads data_reads nvme_submitted non_success payload_ok").split()
BASE_COLUMNS = "depth count op peer policy path wall_med_us cpu_med_us proc_cpu_us rdma_ops cq_reads data_reads nvme_submitted".split()
NUMERIC = "wall_med cpu_med proc_cpu rdma_ops cq_reads data_reads nvme_submitted".split()
PAPER_FIXED_US, PAPER_PER_PAGE_US = 63.0, 2.14  # CUDA fixed cost and cost per 4 KiB page in the paper
CONTROL_LIMIT = 1.5  # a control row this many times slower than its baseline invalidates its run
RDMA_LIMIT = 1.10  # RDMA operations per batch, against the baseline
CPU_LAUNCH_LIMIT, CPU_LAUNCH_SLACK_US = 2.0, 5.0  # launch CPU time of large batches against batch sizes up to 32
GRAPH_LIMIT, GRAPH_SLACK_US = 1.5, 500.0  # graph minus eager latency, against the baseline difference
FUSED_LIMIT = 1.10  # Fused against Pipelined read latency; Fused's speculation costs up to 9% at a live peer
OK, REGRESSED, STRUCTURAL, INVALID, FAILED, NEW = "ok", "REGRESSED", "STRUCTURAL", "INVALID", "FAILED", "new"


def parse(spec):
    """Records of one DEPTH=FILE argument: a perf CSV or a baseline file."""
    depth, path = spec.split("=", 1)
    records = []
    with open(path) as f:
        for line in f:
            fields = line.rstrip("\n").split(",")
            if line.startswith("#") or len(fields) not in (len(PERF_COLUMNS), len(BASE_COLUMNS)):
                continue
            perf = len(fields) == len(PERF_COLUMNS)
            if fields[1 if perf else 0] == ("op" if perf else "depth"):
                continue
            if perf:  # count,op,peer,policy,path,samples
                count, op, peer, policy, path, samples = fields[:6]
                values = [fields[i] for i in (7, 10, 12, 13, 14, 15, 16)]
                bad = int(fields[17]) != 0 or fields[18] != "yes"
            else:  # depth,count,op,peer,policy,path
                depth, count, op, peer, policy, path, samples = fields[:6] + ["0"]
                values = fields[6:13]
                bad = False
            records.append({
                "depth": int(depth), "count": int(count), "op": op, "peer": peer, "policy": policy, "path": path,
                "samples": int(samples),
                **{n: float(x) if x else 0.0 for n, x in zip(NUMERIC, values)},
                "bad": bad,
            })
    return records


def key(r):
    return r["depth"], r["count"], r["op"], r["peer"], r["policy"], r["path"]


def group(records):
    return {key(r): r for r in records if r["count"]}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="DEPTH=FILE.csv")
    p.add_argument("--baseline", default=os.path.join(here, "perf_baseline.csv"))
    p.add_argument("--cpu-baseline", default=os.path.join(here, "perf_cpu_baseline.csv"))
    p.add_argument("--tolerance", type=float, default=20.0,
                   help="percent by which median wall time or process CPU time may exceed the baseline")
    p.add_argument("--strict", action="store_true", help="exit 1 on any failure; the default only reports")
    p.add_argument("--update", action="store_true", help="write the runs into the baseline file and exit")
    args = p.parse_args()

    sources = [parse(spec) for spec in args.runs]
    if args.update:
        rows = sorted((r for s in sources for r in s), key=key)
        with open(args.baseline, "w") as f:
            f.write("# MFlashKV MUSA performance baseline: medians of one perf run per row, 300 samples.\n"
                    "# depth is the queue depth of the run; count 0 rows are the memset controls of the run.\n"
                    "# Regenerate after a change that is meant to move performance:\n"
                    "#   python3 tests/musa_perf_compare.py --update 256=ram_d256.csv 2048=ram_d2048.csv\n")
            f.write(",".join(BASE_COLUMNS) + "\n")
            for r in rows:
                f.write(",".join([str(r[c]) for c in ("depth", "count", "op", "peer", "policy", "path")] +
                                 [f"{r[n]:g}" for n in NUMERIC]) + "\n")
        print(f"musa_perf_compare: wrote {len(rows)} rows to {args.baseline}")
        return 0

    base = group(parse(f"0={args.baseline}"))
    base_controls = [r for r in parse(f"0={args.baseline}") if not r["count"]]
    cpu = {}
    if os.path.exists(args.cpu_baseline):  # columns: count,op,threads,samples,wall_min_us,wall_med_us,...
        with open(args.cpu_baseline) as f:
            for line in f:
                c = line.split(",")
                if c[0].isdigit():
                    cpu[(int(c[0]), c[1], int(c[2]))] = float(c[5])
    control = lambda rs, path, n: min(r[n] for r in rs if r["path"] == path)

    cand, verdict, why = {}, {}, {}
    invalid_files = set()
    for spec, records in zip(args.runs, sources):
        controls = [r for r in records if not r["count"]]
        try:
            slow = [r for r in controls if any(r[n] > CONTROL_LIMIT * control(base_controls, r["path"], n)
                                               for n in ("wall_med", "cpu_med", "proc_cpu"))]
        except ValueError:
            slow = []  # no control row to compare with
        if slow:
            invalid_files.add(spec)
            print(f"INVALID run {spec}: memset control slower than the baseline: " +
                  ", ".join(f"{r['path']} {r['wall_med']:.1f} us" for r in slow))
        for r in records:
            if r["count"]:
                cand[key(r)] = r
                verdict[key(r)] = INVALID if slow else OK

    rows = [r for r in cand.values() if verdict[key(r)] != INVALID]
    broken = [r for r in rows if r["bad"]]
    rows = [r for r in rows if not r["bad"]]
    for r in broken:
        verdict[key(r)] = FAILED

    def by(*names):
        out = {}
        for r in rows:
            out.setdefault(tuple(r[n] for n in names), []).append(r)
        return out

    # Structure.
    for _, rs in sorted(by("depth", "op", "peer", "policy", "path").items()):
        small = [r["cpu_med"] for r in rs if r["count"] <= 32]
        if small:
            for r in rs:
                if r["count"] > 32 and r["cpu_med"] > CPU_LAUNCH_LIMIT * max(small) + CPU_LAUNCH_SLACK_US:
                    verdict[key(r)] = STRUCTURAL
                    why.setdefault(key(r), []).append(f"launch CPU {r['cpu_med']:.1f} us at batch {r['count']}")
    for k, r in sorted(cand.items()):
        if verdict[k] != OK:
            continue
        b = base.get(k)
        if b and r["rdma_ops"] > RDMA_LIMIT * b["rdma_ops"] + 1:
            verdict[k] = STRUCTURAL
            why.setdefault(k, []).append(f"{r['rdma_ops']:.1f} RDMA operations, baseline {b['rdma_ops']:.1f}")
    for (depth, count, op, peer, policy, path), rs in sorted(by("depth", "count", "op", "peer", "policy", "path").items()):
        graph, eager = rs[0], base.get((depth, count, op, peer, policy, "eager"))
        if path == "graph" and eager:
            gap = graph["wall_med"] - eager["wall_med"]
            b = base.get((depth, count, op, peer, policy, "graph"))
            reference = b["wall_med"] - eager["wall_med"] if b else 0.0
            if gap > GRAPH_LIMIT * reference + GRAPH_SLACK_US and verdict[key(graph)] == OK:
                verdict[key(graph)] = STRUCTURAL
                why.setdefault(key(graph), []).append(f"graph minus eager {gap:.0f} us")
    for (depth, count, op, peer, path), rs in sorted(by("depth", "count", "op", "peer", "path").items()):
        policies = {r["policy"]: r for r in rs}
        fused, pipelined = policies.get("fused"), policies.get("pipelined")
        if op == "read" and fused and pipelined:
            if verdict[key(fused)] == OK and fused["wall_med"] > FUSED_LIMIT * pipelined["wall_med"]:
                verdict[key(fused)] = STRUCTURAL
                why.setdefault(key(fused), []).append(
                    f"Fused {fused['wall_med']:.0f} us, Pipelined {pipelined['wall_med']:.0f} us")

    # Self-regression.
    tol = args.tolerance / 100
    for k, r in sorted(cand.items()):
        b = base.get(k)
        if not b:
            if verdict[k] == OK:
                verdict[k] = NEW
            continue
        if verdict[k] != OK:
            continue
        worse = [n for n in ("wall_med", "proc_cpu") if r[n] > b[n] * (1 + tol)]
        if worse:
            verdict[k] = REGRESSED
            why[k] = [f"{n} {b[n]:.1f} -> {r[n]:.1f} us" for n in worse]

    order = {v: i for i, v in enumerate((FAILED, INVALID, STRUCTURAL, REGRESSED, NEW, OK))}
    print(f"\n{'dep':>4} {'batch':>5} op    peer policy    path    {'wall us base -> run':>22} {'proc cpu us base -> run':>24}"
          f" {'ops/page':>8} {'CUDA x':>6} {'CPU1 x':>6} {'CPU32 x':>7}  verdict")
    for k in sorted(cand, key=lambda k: (order[verdict[k]], k)):
        r, b = cand[k], base.get(k)
        delta = lambda n: f"{b[n]:9.1f} -> {r[n]:9.1f}" if b else f"{'-':>9} -> {r[n]:9.1f}"
        paper = r["wall_med"] / (PAPER_FIXED_US + PAPER_PER_PAGE_US * r["count"])
        ratio = lambda threads: f"{r['wall_med'] / cpu[(r['count'], r['op'], threads)]:7.2f}" if (r["count"], r["op"], threads) in cpu else f"{'-':>7}"
        notes = "; ".join(why.get(k, []))
        print(f"{k[0]:>4} {k[1]:>5} {k[2]:<5} {k[3]:<4} {k[4]:<9} {k[5]:<7} {delta('wall_med')} ({(r['wall_med'] / b['wall_med'] - 1) * 100 if b else 0:+5.0f}%) "
              f"{delta('proc_cpu')} ({(r['proc_cpu'] / b['proc_cpu'] - 1) * 100 if b else 0:+5.0f}%) {r['rdma_ops'] / r['count']:8.2f} "
              f"{paper:6.2f} {ratio(1)} {ratio(32)}  {verdict[k]}  {notes}")

    counts = {v: list(verdict.values()).count(v) for v in order}
    missed = len([k for k in base if k not in cand])
    print(f"\n{len(cand)} rows compared: " + ", ".join(f"{counts[v]} {v}" for v in order if counts[v]) +
          (f", {missed} baseline rows not run" if missed else "") + f"; tolerance {args.tolerance:g}%")
    print("reference: CUDA x = run latency / (63 us + 2.14 us per page); CPUn x = run latency / CPU O_DIRECT "
          "latency with n threads; both are informational")
    if args.strict and any(counts[v] for v in (FAILED, INVALID, STRUCTURAL, REGRESSED)):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
