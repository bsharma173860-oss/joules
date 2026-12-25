"""joules bench agent: the Agent Memory Wall on your own GPU, in one command.

    joules bench agent                       # starts vLLM with a model that fits your GPU, quick sweep (~10 min)
    joules bench agent --full                # 5 s and 30 s tool pauses, longer steps (~35 min)
    joules bench agent --url http://localhost:8000/v1 --model Qwen/Qwen3-8B   # an engine you already run

AI agents pause between turns (tool calls), and their whole conversation is sent again on every turn. An engine's
prefix cache keeps that history in GPU memory, so a resumed turn only computes the new tokens. While the agents'
combined working set fits in the cache, almost every turn is a cache hit. Past that size the cache evicts histories
that are about to come back, the hit rate collapses and each turn recomputes its whole history: energy per turn and
time to first token jump. That cliff is the Agent Memory Wall (WattOps, "The Agent Memory Wall", 2026).

This command finds it on your machine: it reads the engine's KV-cache size, runs simulated agent sessions from half to
twice what fits, and reports for each step the cache hit rate, GPU energy per turn (from the GPU's own energy counter,
via joules) and resume time to first token, then marks where the wall is. Energy is only reported when joules reads a
real GPU energy counter; otherwise the hit rate and latency are still shown and energy is marked "not measured".

The agent sessions are the paper's synthetic workload (agent-memory-wall, Apache-2.0): each session starts from its
own ~N-token context, then repeats: a tool result is appended, the history is sent, a short answer comes back, and
the session pauses for a log-normal tool wait. Prompts are fixed by seed, so two machines see the same sessions.
"""
from __future__ import annotations

import argparse, http.client, json, math, os, platform, random, re, shutil, signal, statistics, subprocess, sys
import threading, time, urllib.parse, urllib.request, zlib

TABLE_URL = "https://wattops.dev/#/board"
SITE_URL = "https://wattops.dev"
MODELS = [(12, "Qwen/Qwen3-0.6B"), (20, "Qwen/Qwen3-1.7B"), (28, "Qwen/Qwen3-4B"), (10 ** 9, "Qwen/Qwen3-8B")]  # GiB below which

CODE = ("def handler_{i}(event, ctx):\n    # route {r}: validate, enrich, forward\n    items = [x for x in event.get('items', []) if x.get('w', 0) > {k}]\n"
        "    total = sum(x['w'] for x in items)\n    return {{'ok': True, 'n': len(items), 'total': total, 'region': '{r}'}}\n\n")
SUMMARY = "Assistant step {t}: I read the output above, updated the plan and ran the next check on module {m}.\n"


# ---------------------------------------------------------------- the workload (the paper's agent sessions)
def document(tokens: int, rng: random.Random) -> str:
    parts, n, i = [], 0, 0
    while n < tokens * 3.2:                       # ~3.2 characters per token for this text; usage gives the real count
        c = CODE.format(i=i, k=rng.randint(2, 97), r=rng.choice(["eu", "us", "ap", "ca"]))
        parts.append(c); n += len(c); i += 1
    return "".join(parts)


def tool_output(rng: random.Random, t: int, tokens: int) -> str:
    lines, n, i = [], 0, 0
    while n < tokens * 3.2:
        s = f"line {i}: status={'ok' if rng.random() > .1 else 'fail'} value={rng.randint(0, 99999)} path=/srv/app/module_{rng.randint(0, 999)}.py\n"
        lines.append(s); n += len(s); i += 1
    return f"Tool output for step {t}:\n" + "".join(lines)


def ask(base: str, model: str, prompt: str, max_tokens: int, timeout: float = 900) -> dict:
    """One streamed chat completion: time to first token, end-to-end time, and the engine's token usage."""
    u = urllib.parse.urlparse(base.rstrip("/") + "/chat/completions")
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}).encode()
    t0 = time.perf_counter(); ttft = None; usage = None
    conn = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.hostname, u.port, timeout=timeout)
    try:
        conn.request("POST", u.path, body, {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if ttft is None and ((d.get("content") or "") + (d.get("reasoning_content") or "")):
                    ttft = time.perf_counter() - t0
    finally:
        conn.close()
    u = usage or {}
    return {"ttft": ttft, "e2e": time.perf_counter() - t0, "prompt": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "tokens": u.get("completion_tokens") or 0}


def session(sid, base, model, deadline, ctx, a, pause, out, lock):
    rng = random.Random(zlib.crc32(f"agent:{a.seed}:{sid}".encode()))
    history = f"Agent session {sid:04d}. Repository under review:\n\n" + document(ctx, rng) + "\n"
    t = 0
    while time.perf_counter() < deadline:
        history += tool_output(rng, t, a.tool_tokens) + "\nWhat is the next step?\n"
        try:
            r = ask(base, model, history, a.answer_tokens)
            r.update(session=sid, turn=t)
        except Exception as e:  # noqa: BLE001
            r = {"session": sid, "turn": t, "error": repr(e)[:200]}
        with lock:
            out.append(r)
        history += SUMMARY.format(t=t, m=rng.randint(0, 999)); t += 1
        p = math.exp(math.log(pause) + 0.8 * rng.gauss(0, 1))
        time.sleep(max(0.0, min(p, 6 * pause, deadline - time.perf_counter())))


# ---------------------------------------------------------------- the engine
def metrics(base: str) -> dict:
    root = base.rstrip("/").rsplit("/v1", 1)[0]
    try:
        with urllib.request.urlopen(root + "/metrics", timeout=5) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+(\S+)$", line)
        if not m:
            continue
        name, labels, val = m.groups()
        if name.endswith("cache_config_info") and labels:
            lab = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            if lab.get("num_gpu_blocks") and lab.get("block_size"):
                out["capacity"] = int(lab["num_gpu_blocks"]) * int(lab["block_size"])
        for key in ("prefix_cache_queries_total", "prefix_cache_hits_total"):
            if name.endswith(key):
                try:
                    out[key] = out.get(key, 0.0) + float(val)
                except ValueError:
                    pass
    return out


def wait_ready(base: str, proc, timeout: float) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"the engine exited with code {proc.returncode} while starting")
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    raise RuntimeError(f"the engine did not answer at {base} within {timeout:.0f} s")


def start_vllm(model: str, port: int, gpu: int, max_len: int, util: float, log: str):
    exe = shutil.which("vllm")
    cmd = ([exe, "serve", model] if exe else [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model])
    cmd += ["--host", "127.0.0.1", "--port", str(port), "--max-model-len", str(max_len), "--gpu-memory-utilization", str(util),
            "--enable-prefix-caching", "--enable-prompt-tokens-details", "--served-model-name", model]
    if os.environ.get("JOULES_AGENT_ENGINE_CMD"):   # tests: a stand-in engine
        cmd = os.environ["JOULES_AGENT_ENGINE_CMD"].split() + ["--port", str(port), "--model", model]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return p, cmd


def stop(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM); proc.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
    except ProcessLookupError:
        pass


# ---------------------------------------------------------------- the meter
class Meter:
    """GPU energy through joules (the GPU's own counter). None when no real counter is readable."""
    def __init__(self, gpu: int):
        self.ok, self.note, self.s = False, "", None
        try:
            import joules
            self.s = joules.Session(gpus=[gpu], cpu=False, interval=0.1)
            g = [d for d in self.s.devices if d.get("kind") == "gpu"]
            self.name = g[0]["name"] if g else None
            method = (g[0].get("method", "") if g else "")
            self.ok = bool(g) and ("counter" in method or bool(os.environ.get("JOULES_SIMULATE")))
            self.note = f"joules {joules.__version__}, {self.name or 'no GPU'}" + (f" ({method})" if method else "")
            if not self.ok:
                self.note += ": no GPU energy counter, so energy is not reported"
        except Exception as e:  # noqa: BLE001
            self.name = None; self.note = f"joules not usable ({e!r}): energy is not reported"

    def joules(self) -> float | None:
        if not self.ok:
            return None
        snap = self.s.snapshot()
        return sum(j for k, j in snap["devices_j"].items() if not k.startswith(("cpu", "dram")))

    def close(self):
        if self.s:
            try:
                self.s.close()
            except Exception:  # noqa: BLE001
                pass


def gpu_info(gpu: int) -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip()
        name, mem, drv = [x.strip() for x in q.split(",")[:3]]
        g = {"name": name, "memory_gib": round(float(mem) / 1024, 1), "driver": drv}
    except Exception:  # noqa: BLE001
        return {"name": None, "memory_gib": None, "driver": None}
    try:  # the power limit in force (it changes J/token; some clouds cap a GPU below its maximum)
        pl = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=20).stdout.strip()
        g["power_limit_w"] = round(float(pl), 1)
    except Exception:  # noqa: BLE001
        pass
    return g


def pick_model(mem_gib: float | None) -> str:
    if not mem_gib:
        return MODELS[0][1]
    return next(m for limit, m in MODELS if mem_gib < limit)


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


# ---------------------------------------------------------------- the run
def run_step(a, base, model, n, pause, ctx, meter) -> dict:
    out, lock = [], threading.Lock()
    m0, e0 = metrics(base), meter.joules()
    t0 = time.perf_counter(); deadline = t0 + a.step_s
    th = [threading.Thread(target=session, args=(i, base, model, deadline, ctx, a, pause, out, lock), daemon=True)
          for i in range(n)]
    for i, x in enumerate(th):
        x.start(); time.sleep(min(0.25, a.step_s / 20 / max(n, 1)))
    for x in th:
        x.join()
    wall = time.perf_counter() - t0
    m1, e1 = metrics(base), meter.joules()
    ok = [r for r in out if "error" not in r]
    resumed = [r for r in ok if r["turn"] > 0]
    q = m1.get("prefix_cache_queries_total", 0) - m0.get("prefix_cache_queries_total", 0)
    h = m1.get("prefix_cache_hits_total", 0) - m0.get("prefix_cache_hits_total", 0)
    prompt = sum(r["prompt"] or 0 for r in resumed); cached = sum(r["cached"] or 0 for r in resumed)
    # resumed turns only (a first turn is always a miss); the engine's own counters when usage has no cached count
    hit = (cached / prompt) if (prompt and any(r["cached"] is not None for r in resumed)) else ((h / q) if q > 0 else None)
    src = "resumed turns (usage)" if (prompt and any(r["cached"] is not None for r in resumed)) else "engine counters (all turns)"
    ej = (e1 - e0) if (e0 is not None and e1 is not None) else None
    s = {"sessions": n, "pause_s": pause, "wall_s": round(wall, 1), "turns": len(ok), "failed": len(out) - len(ok),
         "errors": [r["error"] for r in out if "error" in r][:3],
         "hit_rate": round(hit, 4) if hit is not None else None, "hit_rate_source": src,
         "resume_ttft_p50_s": pct([r["ttft"] for r in resumed], .5), "resume_ttft_p90_s": pct([r["ttft"] for r in resumed], .9),
         "gpu_j": round(ej, 1) if ej is not None else None,
         "j_per_turn": round(ej / len(ok), 1) if (ej is not None and ok) else None,
         "j_per_output_token": round(ej / max(1, sum(r["tokens"] for r in ok)), 4) if ej is not None else None,
         "avg_w": round(ej / wall, 1) if ej is not None else None,
         "rows": [[r["session"], r["turn"], r["ttft"], round(r["e2e"], 4), r["prompt"], r["cached"], r["tokens"]] for r in ok]}
    return s


def find_wall(steps: list[dict], capacity: int, ctx: int) -> dict | None:
    """The biggest drop in hit rate between neighbouring session counts at the same pause."""
    best = None
    for pause in sorted({s["pause_s"] for s in steps}):
        ss = [s for s in steps if s["pause_s"] == pause and s["hit_rate"] is not None]
        for x, y in zip(ss, ss[1:]):
            drop = x["hit_rate"] - y["hit_rate"]
            if best is None or drop > best["drop"]:
                best = {"pause_s": pause, "from_sessions": x["sessions"], "to_sessions": y["sessions"], "drop": round(drop, 4),
                        "hit_before": x["hit_rate"], "hit_after": y["hit_rate"],
                        "j_per_turn_before": x["j_per_turn"], "j_per_turn_after": y["j_per_turn"],
                        "ttft_before": x["resume_ttft_p50_s"], "ttft_after": y["resume_ttft_p50_s"]}
    if best:
        best["fits_sessions"] = int(capacity / (ctx * 1.3)) if capacity else None
        best["clear"] = best["drop"] >= 0.15
    return best


def summary(R: dict) -> list[str]:
    w, g = R.get("wall"), R["gpu"]
    lines = [f"Agent Memory Wall on {g.get('name') or 'your GPU'} with {R['model']} ({R['engine']}):"]
    if w and w["clear"]:
        jt = (f", energy per turn {w['j_per_turn_before']} J -> {w['j_per_turn_after']} J"
              if w["j_per_turn_before"] and w["j_per_turn_after"] else "")
        lines.append(f"  The wall is between {w['from_sessions']} and {w['to_sessions']} agents ({w['pause_s']:g} s tool pauses): "
                     f"cache hit rate {w['hit_before']:.0%} -> {w['hit_after']:.0%}{jt}.")
        if w.get("fits_sessions"):
            lines.append(f"  Your KV cache holds about {R['capacity']:,} tokens, i.e. the working set of ~{w['fits_sessions']} such agents.")
    else:
        lines.append("  No clear wall in this range (the hit rate fell by less than 15 points); try --full or more sessions.")
    if not R["energy_measured"]:
        lines.append("  Energy: not measured (" + R["meter"] + ").")
    lines += [f"  Compare GPUs and add your own row: {TABLE_URL}",
              f"  Want your model or engine measured? {SITE_URL}"]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="joules bench agent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="an OpenAI-compatible engine you already run (vLLM with prefix caching); default: start vLLM")
    ap.add_argument("--model", help="the model (default: chosen by GPU memory: Qwen3 0.6B / 1.7B / 4B / 8B)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--full", action="store_true", help="5 s and 30 s pauses, 180 s steps (~35 min); default quick: 5 s, 90 s steps")
    ap.add_argument("--capacity", type=int, help="KV cache size in tokens, if the engine does not report it")
    ap.add_argument("--context", type=int, help="tokens of each agent's starting context (default: sized to your cache)")
    ap.add_argument("--step-s", type=float, help="seconds per step")
    ap.add_argument("--tool-tokens", type=int, default=400)
    ap.add_argument("--answer-tokens", type=int, default=100)
    ap.add_argument("--seed", default="1")
    ap.add_argument("--port", type=int, default=18011)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--startup-timeout", type=float, default=1500)
    ap.add_argument("--out", default="joules-agent-wall")
    a = ap.parse_args(argv)
    a.step_s = a.step_s or (180 if a.full else 90)
    pauses = [5.0, 30.0] if a.full else [5.0]

    g = gpu_info(a.gpu)
    model = a.model or pick_model(g["memory_gib"])
    os.makedirs(a.out, exist_ok=True)
    print(f"GPU {a.gpu}: {g['name'] or 'unknown'} ({g['memory_gib']} GiB). Model: {model}.", flush=True)
    proc, cmd = None, None
    base = a.url
    if not base:
        if not shutil.which("vllm") and not os.environ.get("JOULES_AGENT_ENGINE_CMD"):
            try:
                import vllm  # noqa: F401
            except ImportError:
                print("vLLM is not installed here. Install it (pip install vllm) or point --url at a running engine.")
                return 2
        base = f"http://127.0.0.1:{a.port}/v1"
        print(f"Starting vLLM with prefix caching (log: {a.out}/engine.log) ...", flush=True)
        proc, cmd = start_vllm(model, a.port, a.gpu, a.max_len, a.gpu_util, os.path.join(a.out, "engine.log"))
    meter = None
    try:
        wait_ready(base, proc, a.startup_timeout)
        cap = a.capacity or metrics(base).get("capacity")
        if not cap:
            print("The engine does not report its KV-cache size; give it with --capacity TOKENS.")
            return 2
        ctx = a.context or int(max(1000, min(8000, cap / (8 * 1.3))))    # sized so ~8 agents fit
        fits = max(1, int(cap / (ctx * 1.3)))
        counts = sorted({max(1, fits // 2), fits, max(fits + 1, round(fits * 1.5)), 2 * fits})
        meter = Meter(a.gpu)
        print(f"KV cache: {cap:,} tokens. Each agent starts from ~{ctx:,} tokens, so about {fits} agents fit. "
              f"Sweep: {counts} agents x pauses {[f'{p:g} s' for p in pauses]}, {a.step_s:g} s each. Meter: {meter.note}", flush=True)
        for i in range(3):                                                 # warm-up, unmeasured
            ask(base, model, f"Warm-up {i}.\n" + document(500, random.Random(i)), 8)
        steps = []
        for pause in pauses:
            for n in counts:
                s = run_step(a, base, model, n, pause, ctx, meter)
                steps.append(s)
                hr = f"{s['hit_rate']:.0%}" if s["hit_rate"] is not None else "n/a"
                jt = f"{s['j_per_turn']} J/turn" if s["j_per_turn"] is not None else "energy n/a"
                print(f"  {n:>3} agents, {pause:>4g} s pauses: {s['turns']} turns, {s['failed']} failed, cache hit {hr}, {jt}, "
                      f"resume TTFT p50 {s['resume_ttft_p50_s'] and round(s['resume_ttft_p50_s'], 3)} s", flush=True)
                time.sleep(5)
        R = {"schema": "joules-bench-agent/1", "gpu": g, "model": model, "engine": "vLLM" if not a.url else a.url,
             "engine_command": cmd, "capacity": cap, "context_tokens": ctx, "fits_sessions": fits,
             "energy_measured": bool(meter.ok), "meter": meter.note, "settings": vars(a),
             "host": {"os": platform.platform(), "python": platform.python_version()},
             "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": steps}
        R["wall"] = find_wall(steps, cap, ctx)
        json.dump(R, open(os.path.join(a.out, "agent-wall.json"), "w"), indent=1)
        lines = summary(R)
        open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines) + f"\n\nAll numbers: {a.out}/agent-wall.json")
        return 0 if not any(s["failed"] for s in steps) else 1
    finally:
        if meter:
            meter.close()
        stop(proc)


if __name__ == "__main__":
    sys.exit(main())
