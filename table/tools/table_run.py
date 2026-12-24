"""Make one row of the public energy-per-token table on your own GPU (method: METHOD.md).

    python table_run.py --model Qwen/Qwen3-8B --submitter "Your Name" --out rows/
    python table_run.py --model Qwen/Qwen3-8B --url http://localhost:8000/v1 --engine-name "vLLM 0.33.0" ...

It starts vLLM (or uses the engine at --url), measures the idle GPU with the model loaded, then two fixed loads:
  single  : 1 request at a time, 20 requests
  batch16 : 16 requests in flight, 160 requests
each with fixed prompts (~512 tokens, seed 1) and exactly 256 output tokens (ignore_eos). Energy is the GPU's own
cumulative energy counter read by joules every 0.1 s; a row is refused when no real counter is readable.
Writes rows/<gpu>__<model>__<engine>__<date>/ with row.json, raw/energy.csv, raw/requests.jsonl, raw/env.json, raw/engine.log
(when it starts the engine) and rerun.sh. Check it with validate_row.py before submitting.
"""
from __future__ import annotations

import argparse, csv, json, os, platform, random, re, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.request

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.join(_here, "..", "bench-agent")]  # agentbench.py beside it (joules table/tools) or in ../bench-agent
from agentbench import ask, document, gpu_info, wait_ready, stop  # noqa: E402  (the same client and prompt text)

LOADS = {"single": {"concurrency": 1, "requests": 20}, "batch16": {"concurrency": 16, "requests": 160}}
ISL, OSL, IDLE_S, WARMUP = 512, 256, 30, 4
METHOD_VERSION = "1"


class Recorder(threading.Thread):
    """Cumulative GPU energy every 0.1 s from joules: the raw data every number in the row is computed from."""
    def __init__(self, gpu: int):
        super().__init__(daemon=True)
        import joules
        self.joules = joules.__version__
        self.s = joules.Session(gpus=[gpu], cpu=False, interval=0.1)
        g = [d for d in self.s.devices if d.get("kind") == "gpu"]
        self.method = g[0].get("method", "") if g else ""
        self.device = g[0]["name"] if g else None
        self.real = bool(g) and ("counter" in self.method or bool(os.environ.get("JOULES_SIMULATE")))
        self.rows, self.stop_ = [], False

    def run(self):
        while not self.stop_:
            snap = self.s.snapshot()
            j = sum(v for k, v in snap["devices_j"].items() if not k.startswith(("cpu", "dram")))
            self.rows.append((round(time.time(), 3), round(j, 4)))
            time.sleep(0.1)


def mark(rec: Recorder) -> float:
    time.sleep(0.25)
    return time.time()


def run_load(base, model, name, spec, prompts):
    out, lock, it = [], threading.Lock(), iter(enumerate(prompts[:spec["requests"]]))
    def worker():
        while True:
            with lock:
                nxt = next(it, None)
            if nxt is None:
                return
            i, p = nxt
            t = time.time()
            try:
                r = ask(base, model, p, OSL)
                r.update(load=name, i=i, t_start=round(t, 3), t_end=round(time.time(), 3))
            except Exception as e:  # noqa: BLE001
                r = {"load": name, "i": i, "t_start": round(t, 3), "error": repr(e)[:200]}
            with lock:
                out.append(r)
    th = [threading.Thread(target=worker, daemon=True) for _ in range(spec["concurrency"])]
    for x in th:
        x.start()
    for x in th:
        x.join()
    return out


def compute(energy: list, requests: list, windows: dict, idle_w: float) -> dict:
    """Every number of the row, from the raw files only (validate_row.py calls this too)."""
    def at(t):   # cumulative J at time t, linear between samples
        prev = None
        for ts, j in energy:
            if ts >= t:
                if prev is None:
                    return j
                (t0, j0) = prev
                return j0 + (j - j0) * (t - t0) / (ts - t0) if ts > t0 else j
            prev = (ts, j)
        return energy[-1][1]
    res = {}
    for name, (t0, t1) in windows.items():
        rs = [r for r in requests if r.get("load") == name]
        ok = [r for r in rs if "error" not in r]
        tok = sum(r["tokens"] for r in ok)
        ej, dt = at(t1) - at(t0), t1 - t0
        ttft = sorted(r["ttft"] for r in ok if r.get("ttft") is not None)
        res[name] = {"requests": len(rs), "failed": len(rs) - len(ok), "output_tokens": tok, "window_s": round(dt, 3),
                     "gpu_j": round(ej, 2), "j_per_token": round(ej / tok, 5) if tok else None,
                     "j_per_token_above_idle": round((ej - idle_w * dt) / tok, 5) if tok else None,
                     "tokens_per_s": round(tok / dt, 2) if dt else None, "avg_w": round(ej / dt, 1) if dt else None,
                     "ttft_p50_s": round(ttft[len(ttft) // 2], 4) if ttft else None}
    return res


def rerun_script(argv: list, row: dict) -> str:
    """rerun.sh for the joules repo layout (table/rows/<row>/rerun.sh, table/tools/table_run.py). The run's own output
    folder and name are left out: the person rerunning picks theirs (OUT, SUBMITTER)."""
    keep, skip = [], False
    for x in argv:
        if skip: skip = False; continue
        if x in ("--out", "--submitter"): skip = True; continue
        if x.startswith(("--out=", "--submitter=")): continue
        keep.append(f"'{x}'" if " " in x else x)
    eng = row["engine"].split(" ", 1)
    pins = f"'landauer-gap=={row['joules']}'" + (f" 'vllm=={eng[1]}'" if eng[0] == "vLLM" and len(eng) > 1 else "")
    return ("#!/bin/bash\n"
            f"# Measure this row again: {row['model']} on {row['gpu']} ({row['engine']}). The same GPU type gives a comparable row.\n"
            f"# Needs an NVIDIA GPU with an energy counter, Python 3.10+, and: pip install {pins}\n"
            "# From a joules checkout: bash table/rows/<this row>/rerun.sh   (OUT and SUBMITTER are optional)\n"
            "set -e\n"
            'cd "$(dirname "$0")/../../tools"\n'
            f'python3 table_run.py {" ".join(keep)} --out "${{OUT:-$PWD/../rerun-rows}}" --submitter "${{SUBMITTER:-Contributor}}"\n')


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", s).strip("-").lower()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", help="an engine you already run (else vLLM is started)")
    ap.add_argument("--engine-name", help="e.g. 'vLLM 0.33.0' (required with --url)")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--submitter", required=True, help="your name as it should appear in the table")
    ap.add_argument("--port", type=int, default=18021)
    ap.add_argument("--out", default="rows")
    ap.add_argument("--startup-timeout", type=float, default=1500)
    a = ap.parse_args(argv)
    g = gpu_info(a.gpu)
    rec = Recorder(a.gpu)
    if not rec.real:
        print(f"No GPU energy counter readable ({rec.method or 'no GPU'}): the table only takes measured energy. Not run.")
        return 11
    proc, engine, engine_log = None, a.engine_name, None
    base = a.url
    if not base:
        try:
            import vllm
            engine = engine or f"vLLM {vllm.__version__}"
        except ImportError:
            if not os.environ.get("JOULES_AGENT_ENGINE_CMD"):
                print("vLLM is not installed here (pip install vllm), or give --url and --engine-name."); return 2
            engine = engine or "test engine"
        base = f"http://127.0.0.1:{a.port}/v1"
        exe = shutil.which("vllm")
        cmd = ([exe, "serve", a.model] if exe else [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", a.model])
        cmd += ["--host", "127.0.0.1", "--port", str(a.port), "--max-model-len", "4096", "--gpu-memory-utilization", "0.85",
                "--served-model-name", a.model]
        if os.environ.get("JOULES_AGENT_ENGINE_CMD"):
            cmd = os.environ["JOULES_AGENT_ENGINE_CMD"].split() + ["--port", str(a.port), "--model", a.model]
        engine_log = tempfile.NamedTemporaryFile("w", prefix="table-engine-", suffix=".log", delete=False)
        proc = subprocess.Popen(cmd, stdout=engine_log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu)))
    elif not engine:
        print("--engine-name is required with --url"); return 2
    try:
        wait_ready(base, proc, a.startup_timeout)
        rng = random.Random(1)
        prompts = [f"Request {i}. Summarise what this code does, then list three risks.\n\n" + document(ISL - 20, rng) for i in range(200)]
        for i in range(WARMUP):
            ask(base, a.model, prompts[-1 - i], 16)
        rec.start()
        time.sleep(1)
        i0 = mark(rec); time.sleep(IDLE_S); i1 = mark(rec)
        windows, requests = {}, []
        for name, spec in LOADS.items():
            t0 = mark(rec)
            requests += run_load(base, a.model, name, spec, prompts)
            windows[name] = (t0, mark(rec))
            time.sleep(5)
        rec.stop_ = True; rec.join()
        energy = rec.rows
        idle_j = compute(energy, [], {"idle": (i0, i1)}, 0.0)["idle"]["gpu_j"]
        idle_w = idle_j / (i1 - i0)
        res = compute(energy, requests, windows, idle_w)
        date = time.strftime("%Y-%m-%d", time.gmtime())
        folder = os.path.join(a.out, "__".join(slug(x) for x in (g["name"] or rec.device or "gpu", a.model, engine, date)))
        os.makedirs(os.path.join(folder, "raw"), exist_ok=True)
        with open(os.path.join(folder, "raw", "energy.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["unix_s", "gpu_cumulative_j"]); w.writerows(energy)
        with open(os.path.join(folder, "raw", "requests.jsonl"), "w") as f:
            for r in requests:
                f.write(json.dumps(r) + "\n")
        env = {"gpu": g, "joules": rec.joules, "meter_method": rec.method, "meter_device": rec.device,
               "os": platform.platform(), "python": platform.python_version(), "argv": sys.argv[1:]}
        json.dump(env, open(os.path.join(folder, "raw", "env.json"), "w"), indent=1)
        row = {"method_version": METHOD_VERSION, "gpu": g["name"] or rec.device, "driver": g["driver"], "model": a.model,
               "precision": a.precision, "engine": engine, "input_tokens": ISL, "output_tokens": OSL,
               "loads": LOADS, "windows": {k: list(v) for k, v in windows.items()}, "idle": [i0, i1], "idle_w": round(idle_w, 2),
               "results": res, "joules": rec.joules, "meter": rec.method, "submitter": a.submitter, "date": date,
               "credit_ok": False}
        json.dump(row, open(os.path.join(folder, "row.json"), "w"), indent=1)
        open(os.path.join(folder, "rerun.sh"), "w").write(rerun_script(sys.argv[1:], row))
        os.chmod(os.path.join(folder, "rerun.sh"), 0o755)
        if engine_log:  # the engine's own output, kept with the raw files (not checked by validate_row.py)
            engine_log.flush(); shutil.copyfile(engine_log.name, os.path.join(folder, "raw", "engine.log"))
        for k, v in res.items():
            print(f"{k:>8}: {v['j_per_token']} J/token ({v['j_per_token_above_idle']} above idle), {v['tokens_per_s']} tok/s, "
                  f"{v['failed']} failed")
        print(f"idle {idle_w:.1f} W. Row: {folder}. Set credit_ok true in row.json if you agree to be named, then run validate_row.py.")
        return 0 if all(v["failed"] == 0 for v in res.values()) else 1
    finally:
        stop(proc)
        if engine_log:
            engine_log.close()
            if not os.environ.get("TABLE_KEEP_ENGINE_LOG"): os.unlink(engine_log.name)
            else: print(f"engine log: {engine_log.name}")


if __name__ == "__main__":
    sys.exit(main())
