"""Wait until experiment 02 is fully finished and saved, verify the results, then commit and push.

Usage (from the project root, in a separate terminal):
    uv run python scripts/push_when_done.py            # wait, verify, commit, push
    uv run python scripts/push_when_done.py --dry-run  # verify only, no commit/push
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

RUNS = [f"{algo}_seed{seed}" for algo in ("dqn", "double_dqn") for seed in (0, 1, 2)]
NOTEBOOK = Path("02_dqn_vs_double_dqn.ipynb")
EXP_DIR, MODEL_DIR = Path("eval/exp02"), Path("models/exp02")
FINAL_OUTPUTS = [EXP_DIR / f for f in ("runs_validation.csv", "runs_evaluation.csv",
                                        "dqn_vs_ddqn_curves.png", "dqn_vs_ddqn_behaviour.png")]
TO_COMMIT = ["src", "scripts", "pyproject.toml", "uv.lock", "01_baseline_dqn.ipynb", "02_dqn_vs_double_dqn.ipynb",
             "eval/exp02", "models/exp02", "eval/baseline_dqn_evaluation.csv", "eval/baseline_summary.csv",
             "eval/baseline_dqn_train_history.csv", "eval/baseline_dqn_val_history.csv",
             "eval/baseline_dqn_training.png", "models/baseline_dqn.pt"]
COMMIT_MESSAGE = "Exp 02: DQN vs Double DQN over 3 seeds (shared src/ package, results, models)"


def problems():
    issues, result_files = [], []
    for run in RUNS:
        pt, tr, va = MODEL_DIR / f"{run}.pt", EXP_DIR / f"{run}_train.csv", EXP_DIR / f"{run}_val.csv"
        missing = [p.name for p in (pt, tr, va) if not p.exists()]
        if missing:
            issues.append(f"{run}: missing {missing}")
            continue
        n_train, n_val = len(pd.read_csv(tr)), len(pd.read_csv(va))
        if n_train != 300 or n_val != 30:
            issues.append(f"{run}: {n_train} train rows / {n_val} val rows (expected 300 / 30)")
        result_files += [pt, tr, va]
    for f in FINAL_OUTPUTS:
        if not f.exists():
            issues.append(f"missing final output {f}")
        else:
            result_files.append(f)
    if issues:
        return issues

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if any(c.get("execution_count") is None for c in code_cells):
        issues.append("notebook not saved with all cells executed (save it with Ctrl+S once finished)")
    errors = [o.get("ename") for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    if errors:
        issues.append(f"notebook contains errors: {errors}")
    if NOTEBOOK.stat().st_mtime < max(f.stat().st_mtime for f in result_files):
        issues.append("notebook saved before the last results were written (save it again)")
    return issues


def git(*args, check=True):
    out = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and out.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{out.stderr.strip()}")
    return out.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--poll", type=int, default=60, help="seconds between checks")
    parser.add_argument("--max-hours", type=float, default=6)
    args = parser.parse_args()

    deadline = time.time() + args.max_hours * 3600
    while True:
        issues = problems()
        if not issues:
            break
        if time.time() > deadline:
            sys.exit("Timeout. Remaining issues:\n- " + "\n- ".join(issues))
        print(time.strftime("%H:%M:%S"), "| waiting:", issues[0], f"(+{len(issues) - 1} more)" if len(issues) > 1 else "")
        time.sleep(args.poll)
    print("All 6 runs complete, final outputs present, notebook saved without errors.")

    if args.dry_run:
        print("Dry run: nothing committed.")
        return
    git("rev-parse", "--is-inside-work-tree")
    if not git("remote", check=False):
        sys.exit("No git remote configured (git remote add origin <url>).")
    if not git("config", "user.name", check=False) or not git("config", "user.email", check=False):
        sys.exit("Set your identity first: git config user.name / user.email")

    git("add", "--", *[p for p in TO_COMMIT if Path(p).exists()])
    staged = git("diff", "--cached", "--name-only")
    if not staged:
        print("Nothing new to commit.")
        return
    print("Committing:\n  " + staged.replace("\n", "\n  "))
    git("commit", "-m", COMMIT_MESSAGE)
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    git("push", "-u", "origin", branch)
    print(f"Pushed to origin/{branch}.")


if __name__ == "__main__":
    main()
