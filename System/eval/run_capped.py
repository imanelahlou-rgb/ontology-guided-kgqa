"""Launch eval/run_eval100.py and kill it if the cost of THIS run exceeds a cap (USD), checked every 3 s on the
flushed results.jsonl (gpt-4o price assumed by the harness: 2.50 / 10.00 USD per 1M input / output tokens).
Usage (from System/): venv_kgqa\\Scripts\\python.exe eval\\run_capped.py <cap_usd> <out_dir> <dataset> [extra harness args]
The harness is always run with --router v4 --generation-fixes --city-fixes; extra harness args (e.g. --fewshot off,
--v8-improvements, --self-consistency, --sparql-model gpt-4.1) are passed through. The cap uses the per-call priced cost
when the rows carry it (cost_usd, per-model prices), else the gpt-4o price.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SYSTEM = Path(__file__).resolve().parents[1]
CAP, OUT, DATASET = float(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3]
assert not OUT.exists(), f"{OUT} exists: refusing to overwrite"
env = dict(os.environ, PYTHONPATH="..;.")
log = open(str(OUT) + ".log", "w", encoding="utf-8")
cmd = [str(SYSTEM / "venv_kgqa/Scripts/python.exe"), "-u", "eval/run_eval100.py", "--router", "v4", "--generation-fixes",
       "--city-fixes", "--dataset", DATASET, "--out", str(OUT)] + sys.argv[4:]
p = subprocess.Popen(cmd, cwd=SYSTEM, env=env, stdout=log, stderr=subprocess.STDOUT)


def cost():
    f = OUT / "results.jsonl"
    if not f.exists():
        return 0.0, 0
    rows = [json.loads(line) for line in f.open(encoding="utf-8") if line.strip()]
    if rows and all("cost_usd" in r for r in rows):  # per-call priced cost written by the harness (2026-12-03)
        return sum(r["cost_usd"] for r in rows), len(rows)
    return (sum(r.get("prompt_tokens") or 0 for r in rows) / 1e6 * 2.5
            + sum(r.get("completion_tokens") or 0 for r in rows) / 1e6 * 10), len(rows)


while p.poll() is None:
    c, n = cost()
    if c > CAP:
        p.kill()
        print(f"KILLED by cost cap: {c:.4f} USD after {n} questions", flush=True)
        break
    time.sleep(3)
c, n = cost()
print(f"exit={p.returncode} questions={n} cost={c:.4f} USD", flush=True)
