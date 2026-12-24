# Energy per token of open models: the method (v1)

One row = one GPU × one model × one engine. Every number in a row is computed from raw files that ship with it, and
anyone can rerun it. Energy is only reported when it comes from the GPU's own energy counter. Estimates are not
accepted.

## What one row measures (`table_run.py`)
1. **The engine starts with the model loaded:** vLLM by default, or any OpenAI-compatible engine given with `--url`.
   Four warm-up requests are not measured.
2. **Idle:** 30 s with the model loaded and no requests. This gives the row's idle power.
3. **Load `single`:** 20 requests, one at a time. This is the "one user" number.
4. **Load `batch16`:** 160 requests, 16 in flight. This is the "serving" number.
5. **Both loads use the same requests:** a fixed 512-token document with a one-line instruction (seed 1, the same text
   on every machine), and exactly **256 output tokens** per request (`ignore_eos`). With a model's chat template the
   engine counts about 610-620 prompt tokens (Qwen3: 611-615); the table shows the measured median per row. The
   engine's own usage counts are used.
6. **Energy:** joules reads the GPU's cumulative energy counter (NVML) every 0.1 s, the whole time. Each load's energy
   is the counter's difference between its start and end.

**Reported per load:**
- J per output token, total and above idle (idle W × the load's duration subtracted);
- output tokens per second;
- time to first token p50;
- average GPU power.

**Not in the number:** CPU, memory, fans and the rest of the machine. The table says "GPU energy", and that is all it
claims.

## Rules
- **GPU energy counter only:** a row whose meter is not a counter (`raw/env.json`, `meter_method`) is refused.
- **No failed requests:** every request returns exactly 256 output tokens.
- **Nothing tuned per row:** the engine's defaults, the model's own precision (stated), and the max model length the
  script sets. A row with other settings is a different row and says so in `engine`.
- **Comparable rows:** a row names its GPU, driver, model, precision, engine and version, and the joules version.
  Rows are compared within the same method version only.
- **Credit:** the submitter is named in the table only if they agree (`credit_ok: true`). One yes is enough.
- **Checked on entry:** `validate_row.py` recomputes every number from `raw/` and refuses a row that differs by more
  than 0.5%, or that misses a file.

## A row's folder
```
<gpu>__<model>__<engine>__<date>/
  row.json            the row (see table_run.py: results per load, idle W, settings, submitter, credit_ok)
  rerun.sh            the exact command that produced it
  raw/energy.csv      unix time, cumulative GPU joules, every 0.1 s
  raw/requests.jsonl  every request: load, start/end, ttft, tokens, prompt tokens
  raw/env.json        GPU, driver, joules version and meter method, OS, the command line
```

## Limits
- **One GPU per row.** Multi-GPU (tensor-parallel) rows need method v2.
- **The workload is synthetic:** code-like text, 512 in and 256 out. Real traffic differs, so the table compares
  GPUs, models and engines under one fixed load. It does not predict any particular application.
- **Some counters are coarse.** On A100/H100 class GPUs, NVML's power readings sample only part of the time. The
  energy counter used here is cumulative, which avoids that problem, but very short loads would still be noisy. The
  `single` load runs for at least a minute on any current GPU.
