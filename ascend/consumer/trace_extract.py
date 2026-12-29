"""Keep only anonymized, replayable task rows from the private v0.2 msprof trace."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

import profile_trace as prof
from analyze import read, require, write

DIRECTIONS = {"host to device": "H2D", "device to host": "D2H", "other": "other"}
EVENTS = {"MEMCPY_ASYNC", "EVENT_RECORD", "EVENT_WAIT"}
CORES = {"AI_CORE", "AI_CUBE_CORE", "AIC", "AI_VECTOR_CORE", "PCIE_DMA_SQE"}


def export(events):
    calls, _ = prof.parse(events)
    links = {key: i for i, key in enumerate(calls)}
    streams = {}
    rows = []
    for event in events:
        if event.get("ph") != "X":
            continue
        raw = event["name"]
        op = raw if raw in EVENTS else prof.kind(raw)
        if not op:
            continue
        args = event["args"]
        owner = streams.setdefault(event["tid"], len(streams))
        core = "" if op in ("EVENT_RECORD", "EVENT_WAIT") else args["Task Type"]
        require(core in CORES or core == "", "task category")
        row = dict(
            op=op,
            engine=core,
            stream=owner,
            start_ns=prof.ns(event["ts"]),
            duration_ns=prof.ns(event["dur"]),
            call="",
            mode="",
            reported_bytes="",
            reported_direction="",
        )
        if op == "MEMCPY_ASYNC":
            key = args["connection_id"]
            row.update(
                call=links[key],
                mode=calls[key],
                reported_bytes=int(args["size(B)"]),
                reported_direction=DIRECTIONS[args["operation"]],
            )
        rows.append(row)
    rows.sort(key=lambda row: row["start_ns"])
    origin = rows[0]["start_ns"]
    for row in rows:
        row["start_ns"] -= origin
    return rows


def rebuild(rows):
    # The parser needs only the call type and association on the host side.
    # Keep actual task timings on the device side, relative to the first task.
    modes = {v: k for k, v in prof.API.items()}
    calls = {}
    events = []
    for row in rows:
        label = row["op"]
        require(label in EVENTS | prof.VECTOR | prof.CUBE, "unrecognized event")
        link = -1
        if label == "MEMCPY_ASYNC":
            link = int(row["call"])
            mode = row["mode"]
            require(calls.setdefault(link, mode) == mode, "inconsistent call")
            require(int(row["reported_bytes"]) >= 0, "invalid size")
            require(row["reported_direction"] in DIRECTIONS.values(), "direction")
        events.append(
            dict(
                ph="X",
                name=label,
                tid=int(row["stream"]),
                ts=Decimal(row["start_ns"]) / 1000,
                dur=Decimal(row["duration_ns"]) / 1000,
                args={"Task Type": row["engine"], "connection_id": link},
            )
        )
    require(set(calls) == set(range(len(calls))), "call index")
    events.extend(
        dict(ph="X", name=modes[mode], args={"connection_id": key}) for key, mode in calls.items()
    )
    return events


def plan_order(plan):
    return [
        int(t[1])
        for t in map(str.split, plan.read_text().splitlines())
        if t[0] == "0" and t[1] in ("1", "16") and t[2] == "0"
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plan = plan_order(Path(__file__).resolve().parent.parent / "attention/a.plan")
    original = json.loads(args.timeline.read_bytes())
    expected = prof.diagnose(original, plan)
    rows = export(original)
    require(prof.diagnose(rebuild(rows), plan) == expected, "projection changed trace")
    write(args.destination, rows)
    require(prof.diagnose(rebuild(read(args.destination)), plan) == expected, "trace round trip")
    print(f"Verified {len(rows)} relative task rows against the original timeline.")


if __name__ == "__main__":
    main()
