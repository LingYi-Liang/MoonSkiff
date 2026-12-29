"""Exploratory summaries, separate from the predeclared A/B decisions in analyze.py."""

from itertools import product
from statistics import median

from analyze import ARMS, NAMES, RS, require


def fragmentation(runs):
    """Different maps at R=1 and R=16. Pair on sweep; never treat maps as identical."""
    rows = []
    for arm in range(4):
        for metric in ("reload_us", "wall_us"):
            for consumer in NAMES:

                def times(r):
                    return [
                        samples[s, r, consumer, arm, metric] for samples in runs for s in range(6)
                    ]

                a, b = times(1), times(16)
                delta = [v - u for u, v in zip(a, b, strict=True)]
                rows.append(
                    dict(
                        arm=ARMS[arm],
                        metric=metric,
                        consumer=consumer,
                        r1_us=median(a),
                        r16_us=median(b),
                        paired_penalty_us=median(delta),
                        positive=sum(d > 0 for d in delta),
                        process_a_us=median(delta[:6]),
                        process_b_us=median(delta[6:]),
                    )
                )
    return rows


def headroom(runs):
    """Give each (consumer, R) cell equal weight. Charge no lookup or tuning cost."""
    rows = []
    keys = list(product(NAMES, RS))
    for fit, test in (("ab", "ab"), ("a", "b"), ("b", "a")):

        def latency(subset, cell, arm):
            name, r = cell
            return median(
                runs["ab".index(t)][s, r, name, arm, "wall_us"] for t in subset for s in range(6)
            )

        best = min(range(4), key=lambda a: sum(latency(fit, k, a) for k in keys))
        fixed = sum(latency(test, k, best) for k in keys)
        lookup = sum(
            latency(test, k, min(range(4), key=lambda a: latency(fit, k, a))) for k in keys
        )
        oracle = sum(min(latency(test, k, a) for a in range(4)) for k in keys)
        require(oracle <= min(fixed, lookup), "inconsistent ideal lower bound")
        rows.append(
            dict(
                fit=fit,
                test=test,
                cells=len(keys),
                fixed_arm=ARMS[best],
                fixed_us=fixed / len(keys),
                lookup_us=lookup / len(keys),
                oracle_us=oracle / len(keys),
                lookup_saving_pct=100 * (1 - lookup / fixed),
                oracle_saving_pct=100 * (1 - oracle / fixed),
            )
        )
    return rows


def windows(cycles, layers):
    """Only the matched diagnostic windows. The first layer has a compulsory initial wait."""
    rows = []
    for item in cycles:
        if item["stage"] != "profiled":
            continue
        group = [x for x in layers if x["seq"] == item["seq"]]
        require([x["layer"] for x in group] == list(range(8)), "incomplete diagnostic")
        gaps = [x["exposed_wait_ns"] for x in group[1:]]
        rows.append(
            dict(
                consumer=item["consumer"],
                r=item["r"],
                arm=ARMS[item["arm"]],
                first_ready_us=group[0]["ready_ns"] / 1000,
                wait_after_first_us=sum(gaps) / 1000,
                waiting_layers=sum(x > 0 for x in gaps),
                last_ready_us=group[-1]["ready_ns"] / 1000,
                after_last_ready_us=(group[-1]["end_ns"] - group[-1]["ready_ns"]) / 1000,
                reload_overlap_pct=item["reload_overlap_pct"],
                device_window_us=item["reload_to_last_attention_us"],
            )
        )
    return rows
