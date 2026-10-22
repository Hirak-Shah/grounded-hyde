"""Run the LLM experiments end to end. Every LLM call is cached, so a rerun resumes where it stopped.

Main model (llm.providers.<provider>.model, Nemotron-3.5 Lightning by default), per dataset:
  1. HyDE, seed 0 (run_hyde.py)
  2. ReDE-RF and Grounded HyDE with the LLM judge, with and without the HyDE documents (run_grounded.py)
then HyDE seeds 1 and 2 on every dataset.

--large runs the large-model subset (Nemotron-3 Ultra, about 5 requests/minute on the free tier):
TREC-COVID end to end and SciFact HyDE. Rate limits are per model, so run it in parallel.

Each step logs to logs/<dataset>.<step>.<model>.log; a failed step is reported and the rest still run.

    python scripts/run_experiments.py
    python scripts/run_experiments.py --large
    python scripts/run_experiments.py --datasets scifact --skip-seeds
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

from grounded_hyde.config import load_config, repo_path

SCRIPTS = Path(__file__).resolve().parent
LARGE = "nvidia/nemotron-3-ultra-550b-a55b"


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1])


def run(step: str, script: str, args: list[str], log: Path) -> bool:
    start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {step} ...", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, str(SCRIPTS / script), *args], stdout=f, stderr=subprocess.STDOUT)
    status = "ok" if code == 0 else f"FAILED (exit {code}, see {log})"
    print(f"[{time.strftime('%H:%M:%S')}] {step}: {status} in {(time.time() - start) / 60:.1f} min", flush=True)
    return code == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["scifact", "trec-covid", "nfcorpus", "fiqa"])
    ap.add_argument("--large", action="store_true", help="large-model subset instead of the main runs")
    ap.add_argument("--skip-seeds", action="store_true", help="only seed 0")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    provider = cfg["llm"]["providers"][cfg["llm"]["provider"]]
    logs = repo_path("logs")
    logs.mkdir(exist_ok=True)

    if args.large:
        m, s = LARGE, slug(LARGE)
        run("trec-covid HyDE (large)", "run_hyde.py", ["--dataset", "trec-covid", "--model", m],
            logs / f"trec-covid.hyde.{s}.log")
        run("trec-covid feedback (large)", "run_grounded.py",
            ["--dataset", "trec-covid", "--judge-model", m, "--judge-mode", "pointwise",
             "--hyde", f"hyde.{s}.n8.s0.test.docs.jsonl"],
            logs / f"trec-covid.grounded.{s}.log")
        run("scifact HyDE (large)", "run_hyde.py", ["--dataset", "scifact", "--model", m],
            logs / f"scifact.hyde.{s}.log")
        return

    m = cfg["llm"].get("model") or provider["model"]
    s = slug(m)
    for ds in args.datasets:
        if run(f"{ds} HyDE seed 0", "run_hyde.py", ["--dataset", ds, "--seed", "0"], logs / f"{ds}.hyde.s0.{s}.log"):
            run(f"{ds} feedback", "run_grounded.py", ["--dataset", ds, "--hyde", f"hyde.{s}.n8.s0.test.docs.jsonl"],
                logs / f"{ds}.grounded.{s}.log")
    if not args.skip_seeds:
        for seed in (1, 2):
            for ds in args.datasets:
                run(f"{ds} HyDE seed {seed}", "run_hyde.py", ["--dataset", ds, "--seed", str(seed)],
                    logs / f"{ds}.hyde.s{seed}.{s}.log")


if __name__ == "__main__":
    main()
