"""Export only the task fields used by MoonSkiff from a PRIVATE msprof timeline."""

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

# No arbitrary profiler text, paths, process IDs, hardware IDs or absolute times.
KERNELS = {
    "_Z9attentionPhS_S_": "attention",
    "_Z8kv_writePhS_": "writer",
    "EVENT_RECORD": "record",
    "EVENT_WAIT": "wait",
    "EVENT_RESET": "reset",
}
API = {"AscendCL@aclrtMemcpyAsync": "single", "AscendCL@aclrtMemcpyBatchAsync": "batch"}
DIRECTION = {"host to device": "H2D", "device to host": "D2H", "other": "other"}
COLUMNS = ["kind", "start_ns", "duration_ns", "call", "mode", "reported_bytes", "reported_direction"]


def ns(us):
    value = Decimal(str(us)) * 1000
    if not value.is_finite() or value < 0 or value != int(value):
        raise ValueError("Expected a nonnegative microsecond value with nanosecond precision")
    return int(value)


def extract(path):
    with path.open(encoding="utf-8") as f:
        events = [e for e in json.load(f) if e.get("ph") == "X"]
    calls = {}
    for e in sorted((x for x in events if x["name"] in API), key=lambda t: ns(t["ts"])):
        key = e["args"]["connection_id"]
        if key in calls:
            raise ValueError("Ambiguous connection in this single-process trace")
        calls[key] = (len(calls), API[e["name"]])
    rows = []
    for e in events:
        name = e["name"]
        if name == "MEMCPY_ASYNC":
            args = e["args"]
            if args["Task Type"] != "PCIE_DMA_SQE":
                raise ValueError("Unexpected transfer task type")
            call, mode = calls[args["connection_id"]]
            size = int(args["size(B)"])
            if size < 0:
                raise ValueError("Negative size")
            fields = ["copy", call, mode, size, DIRECTION[args["operation"]]]
        elif name in KERNELS:
            if name.startswith("_Z") and e["args"]["Task Type"] != "AI_VECTOR_CORE":
                raise ValueError("Unexpected kernel type")
            fields = [KERNELS[name], "", "", "", ""]
        else:
            continue
        rows.append((ns(e["ts"]), ns(e["dur"]), fields))
    if {fields[1] for _, _, fields in rows if fields[0] == "copy"} != set(range(len(calls))):
        raise ValueError("Missing device tasks")
    rows.sort(key=lambda r: r[0])
    origin = rows[0][0]
    return [[kind, start - origin, dur, *meta] for start, dur, (kind, *meta) in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = extract(args.timeline)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"Exported {len(rows)} task records. Inspect before sharing.")


if __name__ == "__main__":
    main()
