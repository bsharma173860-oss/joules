"""Check a submitted row before it goes in the table: every number is recomputed from the raw files.

    python validate_row.py rows/<row folder>

Refuses a row when: a file is missing (row.json, raw/energy.csv, raw/requests.jsonl, raw/env.json, rerun.sh); the meter
was not a real GPU energy counter; the method version, input or output lengths differ from METHOD.md; any request
failed or did not produce exactly the fixed output length; a reported number differs from the recomputation by more
than 0.5%; the submitter has not agreed to be credited (credit_ok).
"""
import csv, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_run import compute, LOADS, ISL, OSL, METHOD_VERSION  # noqa: E402


def check(folder: str) -> list[str]:
    bad = []
    need = ["row.json", "raw/energy.csv", "raw/requests.jsonl", "raw/env.json", "rerun.sh"]
    miss = [f for f in need if not os.path.isfile(os.path.join(folder, f))]
    if miss:
        return [f"missing: {', '.join(miss)}"]
    R = json.load(open(os.path.join(folder, "row.json")))
    env = json.load(open(os.path.join(folder, "raw", "env.json")))
    if R.get("method_version") != METHOD_VERSION:
        bad.append(f"method_version {R.get('method_version')} is not {METHOD_VERSION}")
    if R.get("input_tokens") != ISL or R.get("output_tokens") != OSL or R.get("loads") != LOADS:
        bad.append("loads, input or output lengths differ from METHOD.md")
    if "counter" not in (env.get("meter_method") or ""):
        bad.append(f"the meter was not a GPU energy counter ({env.get('meter_method')!r})")
    energy = [(float(a), float(b)) for a, b in list(csv.reader(open(os.path.join(folder, "raw", "energy.csv"))))[1:]]
    reqs = [json.loads(l) for l in open(os.path.join(folder, "raw", "requests.jsonl")) if l.strip()]
    if any(b < a for (_, a), (_, b) in zip(energy, energy[1:])):
        bad.append("the energy counter went backwards")
    for name, spec in LOADS.items():
        rs = [r for r in reqs if r.get("load") == name]
        if len(rs) != spec["requests"]:
            bad.append(f"{name}: {len(rs)} requests, the method says {spec['requests']}")
        if any("error" in r for r in rs):
            bad.append(f"{name}: failed requests")
        if any(r.get("tokens") != OSL for r in rs if "error" not in r):
            bad.append(f"{name}: not every request produced exactly {OSL} output tokens (ignore_eos)")
    win = {k: tuple(v) for k, v in R["windows"].items()}
    idle = compute(energy, [], {"idle": tuple(R["idle"])}, 0.0)["idle"]
    idle_w = idle["gpu_j"] / idle["window_s"]
    if abs(idle_w - R["idle_w"]) > max(0.5, 0.005 * R["idle_w"]):
        bad.append(f"idle {R['idle_w']} W, recomputed {idle_w:.2f} W")
    again = compute(energy, reqs, win, idle_w)
    for name, v in again.items():
        for k in ("j_per_token", "j_per_token_above_idle", "tokens_per_s", "output_tokens"):
            x, y = R["results"][name][k], v[k]
            if x is None or y is None or abs(x - y) > 0.005 * abs(y) + 5e-5:   # 0.5%, plus rounding of near-zero values
                bad.append(f"{name} {k}: reported {x}, recomputed {y}")
    if not R.get("credit_ok"):
        bad.append("credit_ok is false: the submitter must agree to be named (set it true in row.json)")
    return bad


if __name__ == "__main__":
    folder = sys.argv[1]
    probs = check(folder)
    for p in probs:
        print("REFUSED:", p)
    print("ROW OK" if not probs else f"{len(probs)} problem(s)")
    sys.exit(0 if not probs else 1)
