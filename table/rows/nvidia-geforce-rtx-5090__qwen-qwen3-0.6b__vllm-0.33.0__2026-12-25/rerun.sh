#!/bin/bash
# Measure this row again: Qwen/Qwen3-0.6B on NVIDIA GeForce RTX 5090 (vLLM 0.33.0). The same GPU type gives a comparable row.
# Needs an NVIDIA GPU with an energy counter, Python 3.10+, and: pip install 'landauer-gap==0.8.3' 'vllm==0.33.0'
# From a joules checkout: bash table/rows/<this row>/rerun.sh   (OUT and SUBMITTER are optional)
set -e
cd "$(dirname "$0")/../../tools"
python3 table_run.py --model Qwen/Qwen3-0.6B --out "${OUT:-$PWD/../rerun-rows}" --submitter "${SUBMITTER:-Contributor}"
