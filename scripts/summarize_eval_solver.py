"""Print the accuracy table from an eval_solver .jsonl file, also for a run that stopped halfway.

scripts/eval_solver.py writes each setup's 300 answers to data/runs/eval_solver_<model>.jsonl as
soon as the setup is done. If the notebook output is lost (closed browser, lost connection),
the table can be rebuilt from that file.

Run from the project root:
    python scripts/summarize_eval_solver.py                          # every eval_solver_*.jsonl in data/runs
    python scripts/summarize_eval_solver.py data/runs/eval_solver_Qwen3.5-2B.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"


def summarize(path: Path) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows:
        print(f"{path.name}: empty")
        return
    setups = list(dict.fromkeys(r["setup"] for r in rows))  # in the order they were run
    by_setup = defaultdict(list)
    for r in rows:
        by_setup[r["setup"]].append(r)
    categories = sorted({r["category"] for r in rows})
    width = max(12, max(len(s) for s in setups) + 2)

    print(f"\n=== {path.name}: {rows[0]['model']}, {len(setups)} setups, "
          f"{len(by_setup[setups[0]])} questions per setup (random guessing = 0.25)")
    print(f"{'category':24s}" + "".join(f"{s:>{width}s}" for s in setups))
    for category in categories + ["ALL"]:
        line = f"{category:24s}"
        for s in setups:
            sel = [r for r in by_setup[s] if category == "ALL" or r["category"] == category]
            line += f"{sum(r['correct'] for r in sel) / len(sel):>{width}.2f}" if sel else f"{'-':>{width}s}"
        print(line)
    print(f"{'invalid answers':24s}" + "".join(f"{sum(r['invalid'] for r in by_setup[s]):>{width}d}" for s in setups))


def main():
    paths = [Path(p) for p in sys.argv[1:]] or sorted(RUNS.glob("eval_solver_*.jsonl"))
    if not paths:
        print(f"no eval_solver_*.jsonl files in {RUNS}")
    for path in paths:
        summarize(path)


if __name__ == "__main__":
    main()
