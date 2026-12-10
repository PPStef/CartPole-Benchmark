# Legacy: first, single-seed version of the study

These scripts and results are the first version of the study, **superseded**
by the multi-seed pipeline in `src/` and `results/`. They are kept only for
reference and for teaching (they are short and self-contained).

**Do not use the numbers in `legacy/results/` for anything.** They come from a
single training seed per algorithm, with unequal budgets (PPO 40k steps, DQN
60k), and from one LQR weighting only. Under those conditions PPO looked more
robust than the LQR to pole-length mismatch and noise; the multi-seed
evaluation with an LQR weight study showed this to be an artefact of a
favorable seed and of one LQR design (see the paper, Section 5.1).

Run from the repository root, e.g. `python -m legacy.train`; outputs go to
`legacy/results/`.
