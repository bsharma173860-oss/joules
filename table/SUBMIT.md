# Add your GPU to the energy-per-token table

You need an NVIDIA GPU whose energy counter `nvidia-smi` can read (most do), Python 3.10+, `pip install landauer-gap`
(joules), and an engine (by default `pip install vllm`).

```bash
git clone https://github.com/bsharma173860-oss/joules && cd joules/table/tools
python table_run.py --model Qwen/Qwen3-8B --submitter "Your Name" --out ../rows   # or Qwen/Qwen3-0.6B / 1.7B / 4B on smaller GPUs
python validate_row.py ../rows/<your row folder>                                   # must print ROW OK
```

It takes about 10 to 20 minutes on a current GPU. Then:
1. Read `row.json`. If you agree to be credited by name in the public table, set `"credit_ok": true`. Without that,
   the row isn't published.
2. Send the whole row folder (row.json, rerun.sh and raw/) as a pull request to `table/rows/`, or write to us at
   https://wattops.dev/contact and we'll tell you where to send the zip.

**What gets checked:**
- every number is recomputed from your raw files;
- the meter must be the GPU's energy counter;
- no failed requests;
- the method's fixed loads.

Rows that pass are added with your name. Nothing is edited by hand.

**What is published:** row.json, rerun.sh and raw/. That covers your GPU model, driver, OS string, the command line and the
measurements. No hostnames, usernames or IP addresses are recorded. Check raw/env.json before you send it.
