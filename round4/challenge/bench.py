"""Probe physical layout vs batched copies and a library consumer."""

import csv
import ctypes as ct
from datetime import datetime, timezone
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as timer

import numpy as np
import torch
import flashinfer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from round3.bench import fp64  # noqa: E402

ROUTES = ("layer", "pair", "split_save", "split_load", "batch_layer", "batch_pair")
GROUPS = (1, 2, 2, 2, 1, 2)
BACKENDS = ("v4", "flashinfer")
CONFIG = {"smoke": 82511, "a": 96181, "b": 45949}
SOURCES = [
    "round4/challenge/" + n
    for n in ("bench.py", "paths.cu", "build.sh", "env.sh", "run.py", "PROTOCOL.md")
]
SOURCES += [
    "round4/cycle.cu",
    "round3/bench.py",
    "round3/launch.py",
    "round2/reference.json",
    "src/kvbench.cu",
    "src/gqa.cuh",
    "round2/shared.cuh",
    "round2/grouped.cuh",
    "round2/tiled.cuh",
    ".build/kv-paths.so",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(p):
    return sha256((ROOT / p).read_bytes()).hexdigest()


def save_json(p, data):
    with p.open("xb") as f:
        f.write((json.dumps(data, indent=2) + "\n").encode())


class Test:
    def __init__(self):
        self.lib = ct.CDLL(str(ROOT / ".build/kv-paths.so"))
        Int, V = ct.c_int, ct.c_void_p
        for name, types in dict(
            init=[V, V],
            prepare=[Int, Int, Int, V, V],
            poison=[V],
            store_kv=[Int, V],
            get_kv=[Int, Int, V],
            v4=[Int, Int, V, V],
            verify_store=[Int],
            release_ctx=[],
        ).items():
            op = getattr(self.lib, name)
            op.argtypes = types
            op.restype = Int
        self.lib.last_error.restype = ct.c_char_p
        self.lib.last_error.argtypes = []
        bf = torch.bfloat16
        shape = (8, 16, 2, 128, 8, 128)
        self.gold = torch.empty(shape, dtype=bf)
        q = torch.empty((8, 128, 16, 128), dtype=bf)
        self.ok(self.lib.init(self.gold.data_ptr(), q.data_ptr()))
        old = json.loads((ROOT / "round2/reference.json").read_bytes())
        for t, k in [(self.gold, "kv_sha256"), (q, "q_sha256")]:
            assert sha256(t.view(torch.int16).numpy().tobytes()).hexdigest() == old[k]
        self.q = q.cuda()
        self.qs = [layer[:64] for layer in self.q.unbind()]
        self.y = torch.empty_like(self.q, dtype=torch.float32)
        self.bf = torch.empty_like(self.q)
        self.result = [out[:64] for out in self.bf.unbind()]
        self.raw = torch.empty(shape, dtype=bf, device="cuda")
        self.views = {}
        for g in [1, 2]:
            v = self.raw.view(8 // g, 16, g, 2, 128, 8, 128)
            self.views[g] = [v[layer // g, :, layer % g] for layer in range(8)]
            for k in self.views[g]:
                assert k.stride(0) == g * 262144
                assert k.untyped_storage().data_ptr() == self.raw.data_ptr()
        self.ws = torch.empty(64 * 1024**2, dtype=torch.uint8, device="cuda")

        def vec(x):
            return torch.tensor(x, device="cuda", dtype=torch.int32)

        a, b, p, end = vec([0, 64]), vec([0, 16]), vec(list(range(16))), vec([128])
        self.w = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            self.ws,
            kv_layout="NHD",
            backend="fa2",
            use_cuda_graph=True,
            qo_indptr_buf=a.clone(),
            paged_kv_indptr_buf=b.clone(),
            paged_kv_indices_buf=p.clone(),
            paged_kv_last_page_len_buf=end.clone(),
        )
        self.w.plan(
            a,
            b,
            p,
            end,
            16,
            8,
            128,
            128,
            causal=False,
            q_data_type=bf,
            kv_data_type=bf,
            o_data_type=bf,
            non_blocking=False,
        )
        assert self.w._backend == "fa2"
        self.io, self.sm = torch.cuda.Stream(), torch.cuda.Stream()
        self.store = self.io.cuda_stream
        self.compute = self.sm.cuda_stream
        self.ready = [torch.cuda.Event() for _ in range(8)]
        self.done, self.join = torch.cuda.Event(), torch.cuda.Event()
        self.dst = self.y.data_ptr()
        self.reference = fp64(q[:, :64], self.gold)
        self.exact = {}
        self.errors = {}
        torch.cuda.synchronize()

    def ok(self, rc):
        if rc:
            raise RuntimeError(self.lib.last_error().decode("utf8"))

    def config(self, r, s, seed):
        arr = np.empty((r, 3), dtype="int32")
        self.ok(self.lib.prepare(r, s, seed, self.raw.data_ptr(), arr.ctypes.data))
        return arr.tolist()

    def evict(self, route):
        self.ok(self.lib.store_kv(route, self.store))

    def reload(self, route, backend):
        g = GROUPS[route]
        views = self.views[g]
        with torch.cuda.stream(self.sm):
            for layer in range(8):
                self.ok(self.lib.get_kv(route, layer, self.store))
                if layer % g == 0:
                    self.ready[layer].record(self.io)
                    self.sm.wait_event(self.ready[layer])
                if backend == "v4":
                    self.ok(self.lib.v4(route, layer, self.compute, self.dst))
                else:
                    self.w.run(self.qs[layer], views[layer], out=self.result[layer])
            self.join.record(self.sm)
        self.io.wait_event(self.join)

    def capture(self, fn, *args):
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(capture_error_mode="thread_local")
        fn(*args)
        graph.capture_end()
        return graph

    def execute(self, route, backend, save, load):
        # Two host-visible completions. Both include the complete layout lifecycle.
        t0 = timer()
        if save is None:
            self.evict(route)
        else:
            save.replay()
        self.done.record(self.io)
        self.done.synchronize()
        t1 = timer()
        if load is None:
            self.reload(route, backend)
        else:
            load.replay()
        self.done.record(self.io)
        self.done.synchronize()
        t2 = timer()
        return (t1 - t0) / 1e3, (t2 - t1) / 1e3, (t2 - t0) / 1e3

    def validate(self, arm):
        route, backend, _, _ = arm
        self.ok(self.lib.poison(self.store))
        self.raw.fill_(float("nan"))
        result = self.y if backend == "v4" else self.bf
        result.fill_(float("nan"))
        self.execute(*arm)
        self.ok(self.lib.verify_store(route))
        got = self.raw.cpu()
        g = GROUPS[route]
        ref = got.view(8 // g, 16, g, 2, 128, 8, 128)
        correct = self.gold.view(8 // g, g, 16, 2, 128, 8, 128).transpose(1, 2)
        assert torch.equal(ref.view(torch.int16), correct.view(torch.int16))
        y = result[:, :64].cpu().contiguous()
        if backend not in self.exact:
            val = y.float().numpy()
            err = np.abs(val - self.reference)
            worst = float(err.max())
            l2 = float(np.linalg.norm(err) / np.linalg.norm(self.reference))
            bound = float(np.max(err / (0.002 + np.abs(self.reference) / 128)))
            if backend == "v4":
                assert worst < 2e-5
            else:
                assert bound <= 1 and l2 < 0.005
            self.errors[backend] = (
                worst,
                l2,
                bound,
                int(np.sum(err >= 0.002)),
                sha256(y.view(torch.uint8).numpy().tobytes()).hexdigest(),
            )
            self.exact[backend] = y
        assert torch.equal(y.view(torch.uint8), self.exact[backend].view(torch.uint8))
        return self.errors[backend]


def run(out, tag):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    torch.set_num_threads(1)
    if torch.cuda.mem_get_info()[0] < 2600 * 2**20:
        raise RuntimeError("GPU busy")
    out.mkdir(parents=True, exist_ok=False)
    pilot = tag == "smoke"
    rs = [16, 8] if pilot else [1, 8, 12, 16]
    ns, nt = (1, 2) if pilot else (6, 7)
    seed = CONFIG[tag]
    save_json(
        out / "env.json",
        dict(
            utc=now(),
            tag=tag,
            seed=seed,
            sweeps=ns,
            trials=nt,
            r=rs,
            q=64,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            flashinfer=flashinfer.__version__,
            numpy=np.__version__,
            backend="fa2",
            sources={p: digest(p) for p in SOURCES},
        ),
    )
    rng = random.Random(seed * 31)
    t0 = timer()
    bench = Test()
    samples = checks = 0
    with (
        (out / "timing.csv").open("x", newline="") as ft,
        (out / "checks.csv").open("x", newline="") as fc,
        (out / "geometry.csv").open("x", newline="") as fg,
        torch.cuda.stream(bench.io),
        torch.inference_mode(),
    ):
        raw, valid, geo = csv.writer(ft), csv.writer(fc), csv.writer(fg)
        raw.writerow("id sweep r trial slot graph consumer route save_us reload_us wall_us".split())
        valid.writerow(
            "sweep r graph consumer route checked_bytes outputs max_abs rel_l2 bound_ratio old_violations output_sha256".split()
        )
        geo.writerow("sweep runs logical_start host_start npages".split())
        bench.config(16, 999, seed)
        for route, backend in itertools.product(range(len(ROUTES)), BACKENDS):
            bench.execute(route, backend, None, None)
        print("warm", tag, torch.cuda.get_device_name(), flashinfer.__version__, flush=True)
        for s in range(ns):
            rng.shuffle(rs)
            for r in rs:
                spans = bench.config(r, s, seed)
                for row in spans:
                    geo.writerow([s, r, *row])
                arms = []
                for route, backend, graph in itertools.product(
                    range(len(ROUTES)), BACKENDS, (0, 1)
                ):
                    save = bench.capture(bench.evict, route) if graph else None
                    load = bench.capture(bench.reload, route, backend) if graph else None
                    arm = (route, backend, save, load)
                    err = bench.validate(arm)
                    valid.writerow([s, r, graph, backend, ROUTES[route], 67108864, 1048576, *err])
                    checks += 1
                    arms.append(arm)
                for i in range(-2, nt):
                    rng.shuffle(arms)
                    for slot, arm in enumerate(arms):
                        a, b, t = bench.execute(*arm)
                        if i < 0:
                            continue
                        route, backend, save, load = arm
                        raw.writerow(
                            [
                                samples,
                                s,
                                r,
                                i,
                                slot,
                                int(save is not None),
                                backend,
                                ROUTES[route],
                                a,
                                b,
                                t,
                            ]
                        )
                        samples += 1
                del arms, arm, save, load
                for fp in (ft, fc, fg):
                    fp.flush()
                if (out / "STOP").exists():
                    raise RuntimeError("telemetry stop")
                print(tag, s, r, samples, checks, round((timer() - t0) / 1e9, 1), flush=True)
    assert samples == nt * checks == ns * nt * len(rs) * 24
    bench.ok(bench.lib.release_ctx())
    save_json(
        out / "done.json",
        dict(
            utc=now(),
            records=samples,
            checks=checks,
            files={
                x: digest(out / x) for x in ("env.json", "geometry.csv", "checks.csv", "timing.csv")
            },
        ),
    )
    print("PASS", tag, samples, checks, flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    run(Path(sys.argv[1]), sys.argv[2])
