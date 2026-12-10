# Reinforcement Learning vs. Classical Control on CartPole

A self-contained, reproducible study comparing **learned** control (deep
reinforcement learning) with **model-based** classical control on the CartPole
stabilization task (the inverted pendulum on a cart).

| Controller | Type | Uses a model? | Training |
|------------|------|:-------------:|----------|
| **LQR-based** (R = 0.1 and R = 1) | LQR switching law from a numerically linearized model | yes | none |
| **LQG** (R = 1 + Kalman filter) | the same law acting on a steady-state Kalman-filter estimate | yes | none |
| **DQN** | value-based deep RL | no | 60k steps, 5 seeds |
| **PPO** | policy-gradient deep RL | no | 60k steps, 5 seeds |
| **PPO-DR** | PPO trained with domain randomization (length, masses, noise) | no | 60k steps, 5 seeds |

PPO and PPO-DR are also trained for 240k steps (4x budget) to separate the
effect of the budget from that of randomization.

Every controller instance (classical designs + all trained agents) is evaluated
on the same 50 episodes, under nominal dynamics and under test-time
perturbations.

## Main findings

- **Nominal:** both LQR designs balance the pole in 50/50 episodes with no
  training. PPO reaches 414 ± 80 (seed range 291–488), DQN 256 ± 227 (21–490)
  (mean ± sample SD over 5 seeds);
  both learners first solve the task after ~35k steps and then oscillate
  (for PPO this settles with a longer budget, see below).
- **Control quality:** LQR pole-angle RMS 0.31° vs 1.33° (PPO) and 4.56° (DQN);
  PPO flips the push direction on 97% of steps.
- **Robustness (60k budget):** the LQR weight R exposes a classical performance–robustness
  trade-off. With R = 0.1 the LQR fails for pole length ×3–×4; with R = 1 it
  stays at 500 up to ×4. The single R = 1 design matches or beats PPO's five-seed
  mean at 28 of 31 perturbed conditions (exceptions: impulses of 2.5 and 3 rad/s,
  where every controller fails, and σ = 0.3); at σ = 0.2 two individual PPO seeds
  beat every LQR design. PPO wins outright only under sensor noise σ = 0.3
  (beyond the 12° failure angle), where it degrades more gracefully.
- **Each paradigm's own tool:** a Kalman filter (LQG, filter fixed for
  σ = 0.3) keeps the R = 1 law at 500 at every noise level, removing PPO's only
  clear win, but costs it three large-mismatch conditions (cart mass ×3, pole
  length ×3 and ×4), as expected from the loss of LQR margins with an estimator.
- **Training budget:** with 4x the budget (240k steps) PPO reaches 499 ± 1, all
  seeds ≥ 497, and stays ≥ 490 under every mass and length change, i.e. it
  matches the R = 1 design under model mismatch and beats every LQR design on
  raw measurements under heavy noise. It still has ~1.8x the angle error, worse
  impulse rejection, and trails LQG under noise (noise-matched LQG ≥ PPO-4x at
  29 of 31 conditions; the two exceptions are impulse levels where all fail).
- **Domain randomization:** PPO-DR (lengths, masses and noise randomized over
  the test ranges) learns more slowly and scores below plain PPO at both budgets
  (375 ± 48 at 60k, 443 ± 65 at 240k); at 60k its only gain is a narrower
  spread across seeds.
- **Methodological:** a single favorable PPO seed against a single LQR design
  would reverse the conclusion on model mismatch. Evaluate learners over seeds,
  explore the classical design's own freedom and tools, and state (better:
  vary) the training budget before claiming robustness.

All numbers are in `results/multiseed.json`; tables are generated from it.

## Repository layout

```
cartpole-rl/
├── run_all.py              # reproduces every number and figure (~1 h, 2 cores)
├── requirements.txt        # pinned versions used for the paper
├── src/
│   ├── lqr_baseline.py     # LQR: numerical linearization + Riccati
│   ├── lqg.py              # steady-state Kalman filter + LQR switching law (LQG)
│   ├── train_seeds.py      # trains DQN / PPO / PPO_DR (any budget), saves models + curves
│   ├── eval_all.py         # batched evaluation: nominal, quality, mismatch, noise,
│   │                       #   impulses, LQR weight study -> results/multiseed.json
│   ├── figures.py          # publication figures -> results/figures/
│   ├── stats.py            # across-seed summaries (sample SD, ddof=1)
│   └── tables.py           # LaTeX tables from the JSON -> paper/tab_*.tex
├── results/
│   ├── seeds/              # 25 trained models + learning curves
│   ├── figures/            # figures used in the paper
│   └── multiseed.json      # all results
├── paper/                  # LaTeX sections + preview.tex
└── legacy/                 # first, single-seed version: superseded, do not cite
```

## How to run

```bash
git clone https://github.com/PPStef/CartPole-Benchmark
cd CartPole-Benchmark
pip install -r requirements.txt
python run_all.py
python -m src.tables        # regenerate the LaTeX tables
cd paper && pdflatex preview.tex && pdflatex preview.tex
```

Step by step:

```bash
python -m src.train_seeds DQN 0 1 2 3 4
python -m src.train_seeds PPO 0 1 2 3 4
python -m src.train_seeds PPO_DR 0 1 2 3 4        # domain randomization
python -m src.train_seeds PPO_240k 0 1 2 3 4      # budget study (4x)
python -m src.train_seeds PPO_DR_240k 0 1 2 3 4
python -m src.eval_all             # full evaluation
python -m src.eval_all --lqr-only  # refresh only the LQR entries (seconds)
python -m src.eval_all --extensions  # refresh only LQG + PPO_DR + 4x-budget entries
python -m src.stats               # recompute seed summaries (sample SD) from stored per-seed values
python -m src.figures             # all figures; or e.g. `python -m src.figures learning`
python -m src.tables
```

## Notes for teaching / extending

- **R as a design knob.** Change `LQR_VARIANTS` in `eval_all.py` and watch the
  robustness envelope move. Because the deployed law only uses the sign of
  `-Kx`, R does not act through the size of the gains but through the
  orientation of the switching surface: small R weights the cart states more
  (tight cart regulation, better impulse rejection), large R weights them less
  (tolerates pole-length errors and noise). A good exercise on why a bang-bang
  projection changes what the LQR weights mean.
- **Evaluation matters.** Compare a learner's 10-episode training evaluation with
  its 50-episode test: one DQN seed scores 500 vs 37.
- **Seeds matter.** Plot any robustness sweep for one seed only, then for all
  five, and see how the conclusion changes.
- **Estimation vs. robustness.** Compare `LQG` (filter matched to the noise)
  with `LQG_fixed` (filter for σ = 0.3) under pole-length mismatch: the filter
  that helps most under noise is the one that hurts most when the model is wrong.
- **Train for robustness.** `RandomizedCartPole` in `train_seeds.py` shows how
  little code domain randomization needs; change `DR_RANGES` or the budget and
  see what it buys.
- **Continuous control.** Move to `InvertedPendulum` (MuJoCo) so the LQR force is
  applied directly instead of through a bang-bang projection.

## Why LQR uses a numerical Jacobian

`lqr_baseline.py` linearizes the *exact* nonlinear dynamics Gymnasium uses, by
central finite differences around the upright equilibrium, instead of copying a
textbook `A, B`. The linear model is therefore guaranteed to match the simulator,
and the linearization step is shown explicitly.
