"""Negative controls for the experiment. All generated rows live in a temporary directory."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze as stats
import check_record
import host_check
import on_card
import profile_trace as prof
import trace_extract

BASE = host_check.BASE


class ProtocolTest(unittest.TestCase):
    def test_recorded_smoke_requires_the_single_engine_suffix(self):
        # The first on-device attempt passed kernel checks but produced smoke.ref.ref.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for src in check_record.RAW.glob("smoke.*"):
                (out / src.name).write_bytes(src.read_bytes())
            stats.read_run(out, "smoke", BASE)
            single = out / "smoke.ref"
            double = out / "smoke.ref.ref"
            single.rename(double)
            with self.assertRaises(FileNotFoundError) as exc:
                stats.read_run(out, "smoke", BASE)
            self.assertEqual(Path(exc.exception.filename), single)
            double.rename(single)
            stats.read_run(out, "smoke", BASE)

    def test_rounding_is_limited_to_the_descriptive_log_transform(self):
        expected = [{"paired_ratio_change_pct": 0.1, "wall_us": 2.5, "decision": 0}]
        got = [{"paired_ratio_change_pct": "0.1000000000000002", "wall_us": "2.5", "decision": "0"}]
        check_record.same(got, expected, "exact")
        for field, bad in [
            ("paired_ratio_change_pct", "0.10000001"),
            ("paired_ratio_change_pct", "nan"),
            ("wall_us", "2.5000000000000004"),
            ("decision", "1"),
        ]:
            with self.subTest(field=field, bad=bad), patch.dict(got[0], {field: bad}):
                with self.assertRaisesRegex(ValueError, field):
                    check_record.same(got, expected, "altered")

    def test_exact_archived_order(self):
        host_check.check_base()
        for tag in ("a", "b"):
            plan = BASE / f"{tag}.plan"
            timed, checks, direct = stats.expected(plan, tag == "b")
            self.assertEqual((len(timed), len(checks), len(direct)), (3024, 3024, 126))
            old = [
                (int(x["sweep"]), int(x["r"]), int(x["trial"]), int(x["slot"]), int(x["arm"]))
                for x in stats.read(BASE / f"raw/{tag}.csv")
            ]
            for name in stats.NAMES:
                self.assertEqual(
                    [(s, r, j, q, a) for s, r, j, _, q, k, a in timed if k == name], old
                )
            for r in stats.RS:
                self.assertEqual(len({stats.order(s, r, tag == "b") for s in range(6)}), 6)
            smoke = stats.expected(plan, tag == "b", smoke=True)
            self.assertEqual(tuple(map(len, smoke)), (24, 24, 3))

    def test_bad_map(self):
        with tempfile.TemporaryDirectory() as d:
            rows = (BASE / "a.plan").read_text().splitlines()
            x = rows[20].split()
            x[8] = x[7]
            rows[20] = " ".join(x)
            p = Path(d) / "bad"
            p.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, "host slots"):
                stats.expected(p)

    def test_thresholds(self):
        for x, y, expected in [
            ([103] * 12, [100] * 12, 1),
            ([100] * 12, [103] * 12, -1),
            ([101] * 12, [100] * 12, 0),
            ([104] * 9 + [85] * 3, [100] * 12, 0),
            ([120] * 6 + [97] * 6, [100] * 12, 0),
        ]:
            self.assertEqual(stats.compare(x, y)["decision"], expected)
        self.assertEqual(stats.verdict(0, 1), "winner_emerged")
        self.assertEqual(stats.verdict(0, -1), "winner_emerged")
        self.assertEqual(stats.verdict(1, -1), "pair_reversal")
        self.assertEqual(stats.verdict(1, 1), "same_winner")
        self.assertEqual(stats.verdict(0, 0), "both_unclear")
        self.assertEqual(stats.verdict(1, 0), "winner_lost")
        with self.assertRaises(ValueError):
            stats.compare([1] * 11, [2] * 11)

    def test_analysis_with_archived_values(self):
        # Exercise the new table path by duplicating the frozen single-consumer
        # observations. Identical inputs must not fabricate a new winner.
        samples = {}
        for tag in "ab":
            samples[tag] = {}
            for r in stats.RS:
                for s in range(6):
                    for name in stats.NAMES:
                        samples[tag][s, 0, name, -1, "direct_us"] = 1
            from collections import defaultdict

            groups = defaultdict(list)
            for row in stats.read(BASE / f"raw/{tag}.csv"):
                for metric in stats.METRICS:
                    groups[int(row["sweep"]), int(row["r"]), int(row["arm"]), metric].append(
                        float(row[metric])
                    )
            for (s, r, a, m), values in groups.items():
                for name in stats.NAMES:
                    samples[tag][s, r, name, a, m] = stats.median(values)
        tables = stats.tables(samples["a"], samples["b"])
        self.assertEqual(len(tables["transfers.csv"]), 450)
        self.assertEqual(len(tables["sweeps.csv"]), 216)
        self.assertTrue(all(t["decision"] == 0 for t in tables["consumers.csv"]))
        self.assertTrue(
            all(t["outcome"] in ("both_unclear", "same_winner") for t in tables["changes.csv"])
        )
        for row in tables["transfers.csv"]:
            if (
                row["metric"] == "wall_us"
                and row["r"] == 16
                and row["before"] == "plain"
                and row["after"] == "both"
            ):
                self.assertAlmostEqual(row["saved_pct"], 0.08059, places=5)
                self.assertEqual(row["wins"], 6)

    def test_upload_whitelist_and_drift(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            z = p / "job.zip"
            on_card.stage(z)
            with zipfile.ZipFile(z) as archive:
                files = json.loads(archive.read("inputs.json"))
                self.assertEqual(set(archive.namelist()), set(files) | {"inputs.json"})
                for name, checksum in files.items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), checksum)
                self.assertTrue(all(n.startswith(("attention/", "consumer/")) for n in files))
                self.assertFalse(
                    any(n.endswith((".so", ".log", ".db", ".o", ".xz", ".exe")) for n in files)
                )
                archive.extractall(p)
            with (
                patch.object(on_card, "HERE", p / "consumer"),
                patch.object(on_card, "BASE", p / "attention"),
            ):
                on_card.verified_inputs()
                (p / "consumer/pair.asc").write_text("changed")
                with self.assertRaisesRegex(RuntimeError, "differ"):
                    on_card.verified_inputs()
            with self.assertRaises(FileExistsError):
                on_card.stage(z)

    def test_no_profile_or_partial_results(self):
        with self.assertRaises(ValueError):
            stats.read_run(Path("."), "diagnostic", BASE)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                on_card.analyze_device(Path(td))


class EvidenceContractTest(unittest.TestCase):
    """Test the reader on the archived control replicated in memory, never as new device data."""

    def test_reader_demands_matched_evidence(self):
        source = BASE / "raw"
        archived = stats.read(source / "a.csv")
        old = {(int(t["sweep"]), int(t["r"]), int(t["trial"]), int(t["arm"])): t for t in archived}
        signature = stats.read(source / "a.check")[0]["expected_output_fnv"]
        old_checks = stats.read(source / "a.check")
        control = old_checks[0]
        reference = stats.read(source / "a.ref")

        def key(row):
            return (row["sweep"], row["r"], row["trial"], row["arm"])

        by_key = {tuple(map(int, key(t))): t for t in old_checks}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            cases = {}
            real_read = stats.read

            def fixture(path):
                return cases[path.suffix] if path.parent == folder else real_read(path)

            with patch.object(stats, "read", fixture):
                for tag in ("a", "b", "smoke"):
                    times, checks, solos = stats.expected(
                        BASE / ("b.plan" if tag == "b" else "a.plan"), tag == "b", tag == "smoke"
                    )
                    data = (source / "a.log").read_text().split("checked ")[0]
                    label = "smoke" if tag == "smoke" else "full"
                    (folder / (tag + ".log")).write_text(
                        data
                        + f"PASS {label} timed={len(times)} checks={len(checks)} direct={len(solos)}\n"
                    )
                    cases[".accuracy"] = [
                        dict(
                            consumer=n,
                            elements=control["attention_elements"],
                            zero_control="1",
                            output_fnv=signature,
                            max_abs="0",
                            relative_l2="0",
                        )
                        for n in stats.NAMES
                    ]
                    cases[".ref"] = reference
                    cases[".check"] = [
                        dict(by_key[s, r, j, a], consumer=n) for s, r, j, n, a in checks
                    ]
                    cases[".csv"] = [
                        dict(old[s, r, j, a], slot=k, consumer_slot=idx, consumer=n)
                        for s, r, j, idx, k, n, a in times
                    ]
                    cases[".direct"] = [
                        dict(
                            sweep=s,
                            consumer_slot=idx,
                            consumer=n,
                            trial=j,
                            wall_us=old[0, 16, 0, 0]["reload_us"],
                        )
                        for s, idx, n, j in solos
                    ]
                    _, result = stats.read_run(folder, tag, BASE)
                    self.assertEqual(len(result), 123 if tag == "smoke" else 2178)
                for suffix, index, field, value in [
                    (".accuracy", 2, "max_abs", "0.0000201"),
                    (".accuracy", 1, "output_fnv", "0"),
                    (".accuracy", 0, "zero_control", "0"),
                    (".check", 0, "host_bytes", 0),
                    (".csv", 0, "slot", 12),
                    (".csv", 1, "wall_us", "nan"),
                    (".csv", 0, "reload_submit_us", "999999"),
                    (".direct", 0, "wall_us", "inf"),
                    (".ref", 1, "fp32", "999"),
                ]:
                    row = cases[suffix][index]
                    with self.subTest(where=suffix, field=field), patch.dict(row, {field: value}):
                        with self.assertRaises(ValueError):
                            stats.read_run(folder, "smoke", BASE)
                cases[".check"].pop()
                with self.assertRaises(ValueError):
                    stats.read_run(folder, "smoke", BASE)


def make_timeline():
    # Tiny integer test clock for parser assertions only. Never persisted or scored.
    result = []
    tick = 0
    uid = 0

    def add(name, core, stream, link=0):
        nonlocal tick
        result.append(
            {
                "name": name,
                "ph": "X",
                "ts": tick,
                "dur": 1,
                "tid": stream,
                "args": {"Task Type": core, "connection_id": link},
            }
        )
        tick += 1

    def launch(name):
        for k in prof.SEQUENCE[name]:
            add(k, "AI_CORE" if k in prof.CUBE else "AI_VECTOR_CORE", 2)

    for cfg in ("single", "single", "pair", "cube"):
        for _ in range(9):
            launch(cfg)
    for _ in range(8):
        add("kv_write", "AI_VECTOR_CORE", 1)
    order = [(8, k, a) for k in stats.order(0, 8, False) for a in range(4)]
    order.extend((r, k, a) for r in (16, 1) for k in stats.order(0, r, False) for a in (0, 3, 0, 3))
    for r, k, a in order:
        for _ in range(8):
            add("kv_write", "AI_VECTOR_CORE", 1)
        for direction in (0, 1):
            batch = bool(a & (1 << direction))
            for layer in range(8):
                for j in range(r):
                    if not batch or (j == 0 and (layer == 0 or direction == 1)):
                        uid += 1
                        fn = "aclrtMemcpyBatchAsync" if batch else "aclrtMemcpyAsync"
                        add("AscendCL@" + fn, "host", 0, uid)
                    add("MEMCPY_ASYNC", "PCIE_DMA_SQE", 1, uid)
                if direction == 1:
                    add("EVENT_RECORD", "event", 1)
                    add("EVENT_WAIT", "event", 2)
                    launch(k)
    return result


class DiagnosticTest(unittest.TestCase):
    def test_relative_extraction_preserves_the_audited_windows(self):
        events = make_timeline()
        for e in events:
            e["ts"] += 1234567890
            e["args"]["unused"] = "must not be exported"
            if e["name"] == "MEMCPY_ASYNC":
                e["args"].update({"size(B)": 0, "operation": "other"})
        rows = trace_extract.export(events)
        self.assertEqual(min(r["start_ns"] for r in rows), 0)
        self.assertNotIn("must not be exported", json.dumps(rows))
        self.assertEqual(
            prof.diagnose(trace_extract.rebuild(rows), [16, 1]), prof.diagnose(events, [16, 1])
        )
        first = next(r for r in rows if r["op"] == "MEMCPY_ASYNC")
        with patch.dict(first, {"reported_direction": "unrecognized"}):
            with self.assertRaisesRegex(ValueError, "direction"):
                trace_extract.rebuild(rows)

    def test_timeline_and_faults(self):
        data = make_timeline()
        cycles, layers = prof.diagnose(data, [16, 1])
        self.assertEqual((len(cycles), len(layers)), (36, 288))
        self.assertEqual(len([q for q in cycles if q["stage"] == "profiled"]), 12)
        q = next(t for t in data if t["name"] == "cube_qk")
        q["args"]["Task Type"] = "AI_VECTOR_CORE"
        with self.assertRaisesRegex(ValueError, "cube dispatch"):
            prof.diagnose(data, [16, 1])
        q["args"]["Task Type"] = "AI_CORE"
        data.pop(next(i for i, t in enumerate(data) if t["name"] == "EVENT_RECORD"))
        with self.assertRaisesRegex(ValueError, "writer and event"):
            prof.diagnose(data, [16, 1])
        data = make_timeline()
        next(t for t in data if t["name"] == "EVENT_WAIT")["dur"] = 999
        with self.assertRaisesRegex(ValueError, "layer ready"):
            prof.diagnose(data, [16, 1])

    def test_real_kernel_naming(self):
        self.assertEqual(prof.kind("_Z9attentionPhS_S_"), "attention")
        self.assertEqual(prof.kind("_Z14attention_pairPhS_S_"), "attention_pair")
        self.assertEqual(prof.kind("_Z7cube_qkPhS_S_"), "cube_qk")
        self.assertIsNone(prof.kind("another_attention"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
