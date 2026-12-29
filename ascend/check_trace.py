"""Rebuild the independent profiler diagnostics from allowlisted, relative-time events."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from export_trace import COLUMNS

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_trace(study, totals):
    groups, calls = defaultdict(list), defaultdict(list)
    with (HERE / "traces" / (study + ".csv")).open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == COLUMNS, "unexpected fields")
        for row in reader:
            kind = row["kind"]
            start, length = int(row["start_ns"]), int(row["duration_ns"])
            require(start >= 0 and length >= 0, "time")
            groups[kind].append((start, start + length))
            if kind != "copy":
                continue
            call, mode = int(row["call"]), row["mode"]
            size, direction = int(row["reported_bytes"]), row["reported_direction"]
            if mode == "batch":
                require((size, direction) == (0, "other"), "unexpected batch metadata")
            else:
                require(mode == "single" and size > 0 and direction in ("D2H", "H2D"), "single")
            calls[mode].append((call, size, direction))
    rows = []
    for mode, (count, tasks) in zip(("single", "batch"), totals, strict=True):
        data = calls[mode]
        require(len(data) == tasks and len({x[0] for x in data}) == count, "trace counts")
        rows.append(dict(study=study, mode=mode, host_calls=count, copy_tasks=tasks,
                         zero_size=sum(x[1] == 0 for x in data),
                         unknown_direction=sum(x[2] == "other" for x in data)))
    require({c for v in calls.values() for c, _, _ in v} == set(range(sum(x[0] for x in totals))),
            "copy call IDs")
    if study == "copy":
        require(set(groups) == {"copy"}, "copy-only run")
    return rows, groups


def active(intervals):
    require(all(b <= c for (_, b), (c, _) in zip(intervals, intervals[1:])), "task order")
    return sum(b - a for a, b in intervals)


def windows(groups):
    # The trace program checks the attention reference, zero-KV control and writer first.
    attn, writer = groups["attention"], groups["writer"]
    records, waits = groups["record"], groups["wait"]
    require([len(attn), len(writer), len(records), len(waits), len(groups["reset"])]
            == [105, 104, 96, 96, 96], "trace coverage")
    copy = groups["copy"]
    with (HERE / "traces/attention.csv").open(newline="") as f:
        links = [(int(r["call"]), r["mode"], r["reported_direction"], int(r["reported_bytes"]))
                 for r in csv.DictReader(f) if r["kind"] == "copy"]
    schedule = [(8, arm, "warmup") for arm in range(4)]
    schedule += [(r, arm, stage) for r in (1, 16) for stage in ("check", "profiled") for arm in (0, 3)]
    rows = []
    offset = 0
    for i, (r, arm, stage) in enumerate(schedule):
        j, n = 8 * i, 8 * r
        w = writer[8+j:16+j]
        a = attn[9+j:17+j]
        save = copy[offset:offset+n]
        reload = copy[offset+n:offset+2*n]
        counts = []
        for d, direction in enumerate(("D2H", "H2D")):
            ids = links[offset+d*n:offset+(d+1)*n]
            unique = len({k for k, *_ in ids})
            batch = bool(arm & (1 << d))
            if batch:
                require(unique == (1 if d == 0 else 8) and all(v[1] == "batch" for v in ids),
                        "batch grouping")
            else:
                require(unique == n and all(v[2] == direction for v in ids), "copy direction")
                require(sum(v[3] for v in ids) == 64 * 2**20, "payload")
            counts.append(unique)
        offset += 2 * n
        require(w[-1][1] <= save[0][0] and save[-1][1] <= reload[0][0], "writer order")
        for layer in range(8):
            record = records[j+layer]
            require(reload[(layer+1)*r-1][1] <= record[1] and record[0] <= a[layer][0]
                    and waits[j+layer][1] <= a[layer][0], "layer readiness")
        common = sum(max(0, min(b, d) - max(x, y)) for x, b in a for y, d in reload)
        rows.append(dict(seq=i, stage=stage, r=r, arm=arm, save_calls=counts[0], reload_calls=counts[1],
                         tasks=2*n, write_us=active(w)/1000, save_dma_us=active(save)/1000,
                         reload_dma_us=active(reload)/1000, attn_us=active(a)/1000,
                         intersection_us=common/1000,
                         reload_active_overlap_pct=round(100*common/active(reload), 3),
                         attention_active_overlap_pct=round(100*common/active(a), 3),
                         reload_to_last_attention_us=(a[-1][1]-reload[0][0])/1000))
    require(offset == len(copy), "unassigned copies")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    first, _ = read_trace("copy", [(5504, 5504), (432, 5504)])
    second, tasks = read_trace("attention", [(800, 800), (54, 800)])
    with TemporaryDirectory() as td:
        write(Path(td) / "trace-counts.csv", first + second)
        write(Path(td) / "overlap.csv", windows(tasks))
        for f in Path(td).iterdir():
            result = HERE / "results" / f.name
            if args.write:
                result.write_bytes(f.read_bytes())
            else:
                require(f.read_bytes() == result.read_bytes(), f"stale {f.name}")
    print("Verified the two msprof extracts and 96 layer boundaries.")
