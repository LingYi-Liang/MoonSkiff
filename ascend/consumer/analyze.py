"""Offline v0.2 checks. Only paired, unprofiled, complete device runs can be ranked."""

from collections import defaultdict
import csv
from itertools import product
import math
from statistics import median

NAMES = ("single", "pair", "cube")
ARMS = ("plain", "save_batch", "load_batch", "both")
RS = (1, 2, 4, 8, 12, 16)
ORDERS = ("012", "120", "201", "021", "210", "102")
METRICS = ("wall_us", "reload_us", "save_us", "save_submit_us", "reload_submit_us")
PAIRS = ((0, 3), (0, 2), (1, 3), (0, 1), (2, 3))


def require(value, detail):
    if not value:
        raise ValueError(detail)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def order(s, r, b):
    seq = ORDERS[(s + RS.index(r)) % 6]
    return tuple(NAMES[int(i)] for i in (seq[::-1] if b else seq))


def expected(plan, b=False, smoke=False):
    """Produce the v0.1 quartet slots, in a balanced consumer order for every R."""
    rows = [list(map(int, line.split())) for line in plan.read_text().splitlines()]
    require(len(rows) == 340, "plan length")
    for i, x in enumerate(rows):
        s, r, j, *a = x
        p = a[4:]
        require(sorted(a[:4]) == list(range(4)), "quartet")
        require(len(p) == len(set(p)) == 16 and min(p) >= 0 and max(p) < 32, "host slots")
        require(r in RS and r == 1 + sum(y != x + 1 for x, y in zip(p, p[1:])), "span count")
        if i < 16:
            require((s, r, j) == (-1, 8, i), "initial warmup")
    timing, checks, direct = [], [], []
    trials = 1 if smoke else 7
    for s in range(6):
        rr = []
        if not smoke or s == 0:
            for pos, name in enumerate(order(s, 1, b)):
                direct.extend((s, pos, name, j) for j in range(trials))
        for slot in range(6):
            start = 16 + 54 * s + 9 * slot
            r = rows[start][1]
            rr.append(r)
            for j in range(-2, 7):
                require(rows[start + j + 2][:3] == [s, r, j], "trial position")
            if smoke and (s or r not in (1, 16)):
                continue
            for pos, name in enumerate(order(s, r, b)):
                for j in range(trials):
                    for k, arm in enumerate(rows[start + j + 2][3:7]):
                        timing.append((s, r, j, pos, k, name, arm))
                checks.extend((s, r, j, name, arm) for j in range(trials) for arm in range(4))
        require(sorted(rr) == list(RS), "missing R")
    return timing, checks, direct


def verify_accuracy(folder, tag, reference):
    vals = read(folder / (tag + ".accuracy"))
    require([a["consumer"] for a in vals] == list(NAMES), "accuracy arms")
    signs = {}
    for a in vals:
        require(int(a["elements"]) == 1048576 and a["zero_control"] == "1", "negative control")
        require(0 <= float(a["max_abs"]) < 2e-5 and 0 <= float(a["relative_l2"]) < 1e-4, "FP64")
        name = a["consumer"]
        signs[name] = int(a["output_fnv"])
    require(signs["single"] == signs["pair"], "changed AIV bits")
    # These are the original, independently recomputable 3,072 v0.1 sentinel points.
    refs = read(folder / (tag + ".ref"))
    require(len(refs) == 3072, "sample count")
    for x, ref in zip(refs, read(reference), strict=True):
        require(all(x[t] == ref[t] for t in ("layer", "head", "q", "d")), "reference index")
        require(abs(float(x["fp64"]) - float(ref["fp64"])) < 1e-12, "reference drift")
        require(abs(float(x["fp32"]) - float(ref["fp64"])) < 2e-5, "spot check")
    return signs


def read_run(folder, tag, base):
    require(tag in ("smoke", "a", "b"), "a profiler run must never enter ranking")
    smoke = tag == "smoke"
    plan = base / ("b.plan" if tag == "b" else "a.plan")
    timed, checks, direct = expected(plan, tag == "b", smoke)
    lines = (folder / (tag + ".log")).read_text(encoding="utf8", errors="replace").splitlines()
    marker = (
        f"PASS {'smoke' if smoke else 'full'} timed={len(timed)} checks={len(checks)} direct={len(direct)}"
    )
    for token in (
        "soc=Ascend910B2",
        "input 216883482842259863 query 14456844803813706350",
        "PASS permute and missing KV sentinel",
        marker,
    ):
        require(token in lines, f"{tag}: missing {token}")
    signs = verify_accuracy(folder, tag, base / "raw/reference.csv")
    require(f"output={signs['single']}" in lines, "reference fingerprint")
    for c, item in zip(read(folder / (tag + ".check")), checks, strict=True):
        key = tuple(int(c[k]) for k in ("sweep", "r", "trial")) + (c["consumer"], int(c["arm"]))
        require(key == item, "replay position")
        nums = [
            int(c[k]) for k in ("host_bytes", "device_bytes", "attention_elements", "expected_output_fnv")
        ]
        require(nums == [67108864, 67108864, 1048576, signs[c["consumer"]]], "replay evidence")
    samples = defaultdict(list)
    for t, item in zip(read(folder / (tag + ".csv")), timed, strict=True):
        s, r, j, idx, slot = (int(t[k]) for k in ("sweep", "r", "trial", "consumer_slot", "slot"))
        name, arm = t["consumer"], int(t["arm"])
        require((s, r, j, idx, slot, name, arm) == item, "different map or submission order")
        times = [float(t[k]) for k in METRICS]
        w, rx, tx, st, sr = times
        require(all(math.isfinite(x) and x > 0 for x in times), "non-positive or nonfinite time")
        require(abs(tx + rx - w) < 0.003 and st <= tx and sr <= rx, "phase times")
        for metric, value in zip(METRICS, times):
            samples[s, r, name, arm, metric].append(value)
    for t, item in zip(read(folder / (tag + ".direct")), direct, strict=True):
        s, pos, j = (int(t[k]) for k in ("sweep", "consumer_slot", "trial"))
        require((s, pos, t["consumer"], j) == item, "direct order")
        us = float(t["wall_us"])
        require(math.isfinite(us) and us > 0, "direct duration")
        samples[s, 0, t["consumer"], -1, "direct_us"].append(us)
    require(all(len(v) == (1 if smoke else 7) for v in samples.values()), "trials per sweep")
    return signs, {k: median(v) for k, v in samples.items()}


def compare(x, y):
    require(len(x) == len(y) == 12, "need two complete runs")
    a = median(x[:6]) / median(y[:6])
    b = median(x[6:]) / median(y[6:])
    ratio = median(x) / median(y)
    wins = sum(u > v for u, v in zip(x, y))
    losses = sum(u < v for u, v in zip(x, y))
    plus = wins >= 10 and min(a, b) > 1 and ratio >= 1.03
    minus = losses >= 10 and max(a, b) < 1 and 1 / ratio >= 1.03
    return dict(
        before_us=median(x),
        after_us=median(y),
        ratio=ratio,
        saved_pct=100 * (1 - 1 / ratio),
        paired_delta_us=median(u - v for u, v in zip(x, y)),
        ratio_a=a,
        ratio_b=b,
        wins=wins,
        losses=losses,
        decision=int(plus) - int(minus),
    )


def verdict(a, b):
    if a * b == -1:
        return "pair_reversal"
    if a == b:
        return "both_unclear" if not a else "same_winner"
    return "winner_emerged" if not a else "winner_lost"


def tables(a, b):
    def seq(r, name, arm, metric):
        return [run[s, r, name, arm, metric] for run in (a, b) for s in range(6)]

    contrasts, compute, changes, detail = [], [], [], []
    for x, y in (("single", "pair"), ("single", "cube"), ("pair", "cube")):
        compute.append(
            dict(
                before=x,
                after=y,
                metric="direct_us",
                r=0,
                arm="resident",
                **compare(seq(0, x, -1, "direct_us"), seq(0, y, -1, "direct_us")),
            )
        )
        for r, arm, metric in product(RS, range(4), ("reload_us", "wall_us")):
            compute.append(
                dict(
                    before=x,
                    after=y,
                    metric=metric,
                    r=r,
                    arm=ARMS[arm],
                    **compare(seq(r, x, arm, metric), seq(r, y, arm, metric)),
                )
            )
    for r, metric in product(RS, METRICS):
        for lhs, rhs in PAIRS:
            ratios, decisions = {}, {}
            for name in NAMES:
                x, y = seq(r, name, lhs, metric), seq(r, name, rhs, metric)
                stats = compare(x, y)
                contrasts.append(
                    dict(r=r, metric=metric, consumer=name, before=ARMS[lhs], after=ARMS[rhs], **stats)
                )
                ratios[name] = [math.log(u / v) for u, v in zip(x, y)]
                decisions[name] = stats["decision"]
                if metric == "wall_us" and (lhs, rhs) == (0, 3):
                    for j, (u, v) in enumerate(zip(x, y)):
                        detail.append(
                            dict(
                                consumer=name,
                                r=r,
                                run="ab"[j // 6],
                                sweep=j % 6,
                                plain_us=u,
                                both_us=v,
                                delta_us=u - v,
                            )
                        )
            if metric not in ("wall_us", "reload_us"):
                continue
            for name in NAMES[1:]:
                delta = [m - k for m, k in zip(ratios[name], ratios["single"])]
                changes.append(
                    dict(
                        r=r,
                        metric=metric,
                        before=ARMS[lhs],
                        after=ARMS[rhs],
                        consumer=name,
                        single_decision=decisions["single"],
                        candidate_decision=decisions[name],
                        outcome=verdict(decisions["single"], decisions[name]),
                        paired_ratio_change_pct=100 * math.expm1(median(delta)),
                        positive=sum(z > 0 for z in delta),
                    )
                )
    return {
        "transfers.csv": contrasts,
        "consumers.csv": compute,
        "changes.csv": changes,
        "sweeps.csv": detail,
    }
