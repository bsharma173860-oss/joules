"""Write the site's energy-table.json from validated row folders (the rows are the source; this file is generated).

    python export_table.py rows/ --base-url https://github.com/<owner>/joules/tree/main/table/rows --out energy-table.json

Only rows that pass validate_row.py are exported. Each row folder gives one entry per load (in_flight 1 and 16).
Base keys (the Web Lead's `_format`): model, engine, gpu, precision, j_per_token, tokens_per_s, measured_by, rerun_url,
raw_url, date. Optional: gpu_count, power_limit_w, note, j_per_token_above_idle, driver, engine_version,
joules_version, in_flight, submitter_ok, method_id, method, method_version, input_tokens, output_tokens, requests,
energy_scope, meter, j_per_response, j_per_response_above_idle. rerun_url and raw_url must be https (the page drops
other rows). See FIELDS.md for what each field means and the exact formulas.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_row import check  # noqa: E402


# Each GPU model's maximum board power (W). A row measured below it says so in its note, because a power cap changes
# J/token and speed (e.g. a cloud running an H100 NVL at 310 W).
MAX_POWER_W = {"NVIDIA H100 NVL": 400, "NVIDIA H100 PCIe": 350, "NVIDIA H100 80GB HBM3": 700, "NVIDIA GeForce RTX 4090": 450,
               "NVIDIA GeForce RTX 5090": 575, "NVIDIA L40S": 350, "NVIDIA RTX A6000": 300, "NVIDIA A40": 300}


def prompt_median(folder: str, load: str):
    """Prompt tokens as the engine counted them (document + instruction + the model's chat template), median per load."""
    p = sorted(r["prompt"] for r in map(json.loads, open(os.path.join(folder, "raw", "requests.jsonl")))
               if r.get("load") == load and r.get("prompt") is not None)
    return p[len(p) // 2] if p else None


def entries(folder: str, base_url: str) -> list[dict]:
    R = json.load(open(os.path.join(folder, "row.json")))
    env = json.load(open(os.path.join(folder, "raw", "env.json")))
    name = os.path.basename(os.path.normpath(folder))
    url = base_url.rstrip("/") + "/" + name                       # a folder: /tree/ on GitHub
    file_url = url.replace("/tree/", "/blob/", 1)                  # a file: /blob/ (GitHub's own form, no redirect)
    engine, _, version = R["engine"].partition(" ")
    out = []
    for load, res in R["results"].items():
        e = {"model": R["model"], "engine": engine, "gpu": R["gpu"], "precision": R["precision"],
             "j_per_token": res["j_per_token"], "tokens_per_s": res["tokens_per_s"],
             "measured_by": R["submitter"] if R.get("credit_ok") else "Contributor",
             "rerun_url": file_url + "/rerun.sh", "raw_url": url + "/raw", "date": R["date"],
             "gpu_count": 1, "j_per_token_above_idle": res["j_per_token_above_idle"], "driver": R.get("driver"),
             "engine_version": version or None, "joules_version": R.get("joules"), "in_flight": R["loads"][load]["concurrency"],
             "submitter_ok": bool(R.get("credit_ok")),
             # the method, as fields (the page groups and labels by method_id; rows with different ids are never compared)
             "method_id": f"wattops-v{R['method_version']}-c{R['loads'][load]['concurrency']}",
             "method": f"WattOps v{R['method_version']}: fixed {R['input_tokens']}-token document prompt, {R['output_tokens']} output tokens, "
                       f"{R['loads'][load]['concurrency']} in flight, {R['loads'][load]['requests']} requests, GPU energy counter",
             "method_version": R["method_version"], "input_tokens": R["input_tokens"], "output_tokens": R["output_tokens"],
             "prompt_tokens_median": prompt_median(folder, load),
             "requests": R["loads"][load]["requests"], "energy_scope": "gpu", "meter": env.get("meter_method"),
             # per response = per token x output tokens per response (every request returns exactly output_tokens)
             "j_per_response": round(res["j_per_token"] * R["output_tokens"], 2),
             "j_per_response_above_idle": round(res["j_per_token_above_idle"] * R["output_tokens"], 2),
             "note": f"method v{R['method_version']}: ~{R['input_tokens']} in / {R['output_tokens']} out tokens, "
                     f"{R['loads'][load]['requests']} requests, GPU energy counter ({env.get('meter_method')})"}
        pl = (env.get("gpu") or {}).get("power_limit_w")
        if pl:
            e["power_limit_w"] = pl
            mx = MAX_POWER_W.get(R["gpu"])
            if mx and pl < mx - 1:
                e["note"] += f"; power limit {pl:.0f} W, below this GPU's {mx} W maximum"
        out.append(e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("--base-url", required=True, help="https URL of the folder that holds the row folders")
    ap.add_argument("--out", default="energy-table.json")
    a = ap.parse_args()
    if not a.base_url.startswith("https://"):
        sys.exit("--base-url must be https (the page drops rows whose links are not)")
    rows, skipped = [], []
    for name in sorted(os.listdir(a.rows)):
        f = os.path.join(a.rows, name)
        if not os.path.isfile(os.path.join(f, "row.json")):
            continue
        probs = check(f)
        if probs:
            skipped.append((name, probs)); continue
        rows += entries(f, a.base_url)
    json.dump({"rows": rows, "generated_by": "export_table.py (WattOps energy table, method v1): verified rows only"},
              open(a.out, "w"), indent=1)
    print(f"{len(rows)} entries from {len(rows) // 2} rows written to {a.out}")
    for n, p in skipped:
        print(f"skipped {n}: {p[0]}" + (f" (+{len(p) - 1} more)" if len(p) > 1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
