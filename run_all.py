"""
Reproduce every number and figure in the paper:

    1. train DQN, PPO and domain-randomized PPO (PPO_DR), 5 seeds each, equal
       60k-step budget, plus PPO and PPO_DR at a 4x budget for the budget study
       (src/train_seeds.py)
    2. evaluate the LQR-based designs, the LQG designs (src/lqg.py) and all
       trained agents under one protocol (nominal, control quality, mismatch,
       noise, disturbances, LQR and LQG sensitivity)
       -> results/multiseed.json                     (src/eval_all.py)
    3. draw the publication figures -> results/figures/   (src/figures.py)
    4. write the LaTeX tables -> paper/tab_*.tex           (src/tables.py)

Usage:  python run_all.py           (about 1 hour on 2 CPU cores; the 4x-budget
                                     runs take most of it, skip them with --no-budget)
"""

import subprocess
import sys

SEEDS = ["0", "1", "2", "3", "4"]

if __name__ == "__main__":
    algos = ["DQN", "PPO", "PPO_DR"]
    if "--no-budget" not in sys.argv:
        algos += ["PPO_240k", "PPO_DR_240k"]
    print(f"=== [1/4] Training ({', '.join(algos)}; 5 seeds each) ===", flush=True)
    for algo in algos:
        subprocess.run([sys.executable, "-m", "src.train_seeds", algo, *SEEDS], check=True)
    print("\n=== [2/4] Evaluation ===", flush=True)
    subprocess.run([sys.executable, "-m", "src.eval_all"], check=True)
    print("\n=== [3/4] Figures ===", flush=True)
    subprocess.run([sys.executable, "-m", "src.figures"], check=True)
    print("\n=== [4/4] Tables ===", flush=True)
    subprocess.run([sys.executable, "-m", "src.tables"], check=True)
    print("\nDone. See results/multiseed.json, results/figures/ and paper/tab_*.tex.")
