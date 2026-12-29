"""Audit the diagnostic-only trace. No timing from this file is used to rank kernels."""

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from analyze import order, read, require, write

VECTOR = {"attention", "attention_pair", "vector_prob", "kv_write"}
CUBE = {"cube_qk", "cube_pv"}
SEQUENCE = {
    "single": ("attention",),
    "pair": ("attention_pair",),
    "cube": ("cube_qk", "vector_prob", "cube_pv"),
}
API = {"AscendCL@aclrtMemcpyAsync": "single", "AscendCL@aclrtMemcpyBatchAsync": "batch"}


def kind(name):
    # BiSheng can emit the short name or the C++ linker symbol.
    for label in sorted(VECTOR | CUBE, key=len, reverse=True):
        if name == label or name.startswith(f"_Z{len(label)}{label}") or name.startswith(label + "("):
            return label
    return None


def ns(t):
    v = Decimal(str(t)) * 1000
    require(v.is_finite() and v >= 0 and int(v) == v, "ns timestamp")
    return int(v)


def active(rows):
    require(all(x[1] <= y[0] for x, y in zip(rows, rows[1:])), "unexpected overlap in one stream")
    return sum(end - start for start, end, *_ in rows)


def parse(timeline):
    calls = {}
    events = defaultdict(list)
    for e in timeline:
        if e.get("ph") != "X":
            continue
        name = e["name"]
        if name in API:
            uid = e["args"]["connection_id"]
            require(uid not in calls, "duplicate connection")
            calls[uid] = API[name]
            continue
        label = kind(name)
        if label is None:
            if name not in ("MEMCPY_ASYNC", "EVENT_WAIT", "EVENT_RECORD"):
                continue
            label = name
        attrs = e["args"]
        task = attrs["Task Type"]
        if label in CUBE:
            require(task in ("AI_CORE", "AI_CUBE_CORE", "AIC"), f"unconfirmed cube dispatch: {task}")
        if label in VECTOR:
            require(task == "AI_VECTOR_CORE", f"unconfirmed vector dispatch: {task}")
        if label == "MEMCPY_ASYNC":
            require(task == "PCIE_DMA_SQE", f"unexpected copy type: {task}")
        start = ns(e["ts"])
        events[label].append((start, start + ns(e["dur"]), attrs["connection_id"], e["tid"]))
    for lst in events.values():
        lst.sort()
    return calls, events


def diagnose(timeline, plan):
    calls, events = parse(timeline)
    # Engine: eight reference calls, one missing-layer call and eight writer checks.
    # Full-reference pass: eight plus one per variant. These are not measurements.
    selected = {k: events[k][18 if k == "attention" else 9 :] for k in VECTOR | CUBE if k != "kv_write"}
    writers = events["kv_write"][8:]
    copies = events["MEMCPY_ASYNC"]
    records = events["EVENT_RECORD"]
    waits = events["EVENT_WAIT"]
    schedule = [(8, name, a, "warmup") for name in order(0, 8, False) for a in range(4)]
    for r in plan:
        schedule.extend(
            (r, name, arm, stage)
            for name in order(0, r, False)
            for stage in ("check", "profiled")
            for arm in (0, 3)
        )
    require(len(schedule) == 36 and set(plan) == {1, 16}, "unexpected plan")
    require(len(records) == len(writers) == len(waits) == 288, "writer and event counts")
    require(all(len(v) == 96 for v in selected.values()), "missing consumer kernels")
    compute_streams = {q[3] for v in selected.values() for q in v}
    io_streams = {q[3] for q in writers + copies}
    require(
        len(io_streams) == len(compute_streams) == 1 and not io_streams & compute_streams,
        "expected two distinct streams",
    )
    offset = 0
    used = set()
    active_groups = defaultdict(int)
    report, layers = [], []
    for index, (r, name, arm, stage) in enumerate(schedule):
        s, m = index * 8, r * 8
        save = copies[offset : offset + m]
        load = copies[offset + m : offset + 2 * m]
        offset += 2 * m
        call_counts = []
        for d, ops in enumerate((save, load)):
            require(len(ops) == m, "incomplete copy phase")
            keys = {q[2] for q in ops}
            require(not used & keys, "unexpected cross-phase connection")
            used.update(keys)
            batch = bool(arm & (1 << d))
            require(all(calls[v] == ("batch" if batch else "single") for v in keys), "copy method")
            require(len(keys) == ((1 if d == 0 else 8) if batch else m), "host call count")
            call_counts.append(len(keys))
        require(writers[s + 7][1] <= save[0][0] and save[-1][1] <= load[0][0], "write/save/load order")
        kernels = []
        base = load[0][0]
        position = active_groups[name] * 8
        active_groups[name] += 1
        for layer in range(8):
            group = [selected[k][position + layer] for k in SEQUENCE[name]]
            ready = records[s + layer][1]
            previous = kernels[-1][1] if kernels else base
            require(
                load[(layer + 1) * r - 1][1] <= ready
                and ready <= group[0][0]
                and waits[s + layer][1] <= group[0][0],
                "use before layer ready",
            )
            layers.append(
                dict(
                    seq=index,
                    stage=stage,
                    consumer=name,
                    r=r,
                    arm=arm,
                    layer=layer,
                    ready_ns=ready - base,
                    start_ns=group[0][0] - base,
                    end_ns=group[-1][1] - base,
                    exposed_wait_ns=max(0, ready - previous),
                    active_ns=active(group),
                )
            )
            kernels.extend(group)
        intersection = sum(max(0, min(x[1], y[1]) - max(x[0], y[0])) for x in kernels for y in load)
        require(active(load) > 0 and active(kernels) > 0, "zero duration")
        report.append(
            dict(
                seq=index,
                stage=stage,
                consumer=name,
                r=r,
                arm=arm,
                save_calls=call_counts[0],
                reload_calls=call_counts[1],
                device_copy_tasks=2 * m,
                reload_active_us=active(load) / 1000,
                attention_active_us=active(kernels) / 1000,
                intersection_us=intersection / 1000,
                reload_overlap_pct=100 * intersection / active(load),
                reload_to_last_attention_us=(kernels[-1][1] - base) / 1000,
            )
        )
    require(offset == len(copies) and used == set(calls), "unassigned copies")
    return report, layers


def audit(folder):
    (timeline,) = (folder / "trace").rglob("msprof_*.json")
    log = (folder / "profiler.log").read_text(errors="replace")
    require("PASS trace timed=12 checks=12 direct=0" in log, "diagnostic did not finish")
    plan = []
    for line in (folder / "a.plan").read_text().splitlines():
        s, r, j = map(int, line.split()[:3])
        if s == 0 and r in (1, 16) and j == 0:
            plan.append(r)
    report, layers = diagnose(json.loads(timeline.read_bytes()), plan)
    ranks = [(r["r"], r["consumer"], r["arm"]) for r in report if r["stage"] == "profiled"]
    require(
        ranks == [(int(r["r"]), r["consumer"], int(r["arm"])) for r in read(folder / "diagnostic.csv")],
        "trace order",
    )
    write(folder / "trace-cycles.csv", report)
    write(folder / "trace-layers.csv", layers)
    print("Validated 288 dependencies, including both Cube tasks and the Vector stage per hybrid layer.")


if __name__ == "__main__":
    import sys

    audit(Path(sys.argv[1]))
