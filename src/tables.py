"""
Generate the LaTeX tables of the paper directly from results/multiseed.json,
so that no number in a table is ever typed by hand.

Writes paper/tab_main.tex (nominal performance, full width) and
paper/tab_stress.tex (performance-robustness envelope).
Run:  python -m src.tables
"""

import os
import json

ROOT = os.path.join(os.path.dirname(__file__), "..")
d = json.load(open(os.path.join(ROOT, "results", "multiseed.json")))
C = d["controllers"]
G = d["grid"]

# (key in JSON, header line 1, header line 2)
COLS = [("LQR", "LQR", "$R{=}0.1$"), ("LQR_R1", "LQR", "$R{=}1$"),
        ("LQG_fixed", "LQG", "$R{=}1$ + KF"), ("DQN", "DQN", ""),
        ("PPO", "PPO", ""), ("PPO_DR", "PPO-DR", ""),
        ("PPO_240k", "PPO", "$4{\\times}$ budget"), ("PPO_DR_240k", "PPO-DR", "$4{\\times}$ budget")]
LEARNERS = ("DQN", "PPO", "PPO_DR", "PPO_240k", "PPO_DR_240k")
BUDGET_TEX = {"DQN": "$6\\cdot10^{4}$", "PPO": "$6\\cdot10^{4}$", "PPO_DR": "$6\\cdot10^{4}$",
              "PPO_240k": "$2.4\\cdot10^{5}$", "PPO_DR_240k": "$2.4\\cdot10^{5}$"}
STRESS = [("length", 3.0), ("length", 4.0), ("noise", 0.2), ("noise", 0.3),
          ("impulse", 1.0), ("impulse", 1.5)]


def ms(c, key, nd=2, scale=1.0):
    s = C[c]["nominal"][key]
    if len(s["per_seed"]) == 1:
        return f"{s['mean'] * scale:.{nd}f}"
    return f"{s['mean'] * scale:.{nd}f}$\\pm${s['std'] * scale:.{nd}f}"


def r0(v):
    """Integer rounding of a stored mean (two decimals), as used in the text."""
    return int(round(v))


def bold_best(cells, values, eligible, best=min):
    b = best(v for v, e in zip(values, eligible) if e)
    return [f"\\textbf{{{c}}}" if (e and v == b) else c
            for c, v, e in zip(cells, values, eligible)]


def main_table():
    names = [c for c, _, _ in COLS]
    # regulation errors are ranked only among controllers that survive >= 90 % of episodes
    surv = [C[c]["nominal"]["success_rate"]["mean"] >= 0.9 for c in names]
    rows = []
    rows.append(("Return", bold_best([ms(c, "return", 0) for c in names],
                                     [C[c]["nominal"]["return"]["mean"] for c in names],
                                     [True] * len(names), best=max)))
    rows.append(("Seed range of return",
                 ["---" if len(C[c]["nominal"]["return"]["per_seed"]) == 1 else
                  f"[{C[c]['nominal']['return']['min']:.0f}, {C[c]['nominal']['return']['max']:.0f}]"
                  for c in names]))
    rows.append(("Success rate (\\%)", bold_best([ms(c, "success_rate", 0, 100) for c in names],
                                                [C[c]["nominal"]["success_rate"]["mean"] for c in names],
                                                [True] * len(names), best=max)))
    for key, lab in (("rms_theta_deg", "$\\mathrm{RMS}_{\\theta}$ (deg)"),
                     ("rms_x_m", "$\\mathrm{RMS}_{p}$ (m)"),
                     ("mae_theta_deg", "$\\mathrm{IAE}_{\\theta}/T$ (deg)")):
        rows.append((lab, bold_best([ms(c, key, 2) for c in names],
                                    [C[c]["nominal"][key]["mean"] for c in names], surv)))
    rows.append(("Chattering index", [ms(c, "chattering", 2) for c in names]))
    nsolved, tts, inter = [], [], []
    for c in names:
        if c in LEARNERS:
            t = d["training"][c]
            nsolved.append(f"{sum(x is not None for x in t['time_to_solve'])}/5")
            tts.append(f"{t['solve_mean'] / 1e3:.1f}$\\pm${t['solve_std'] / 1e3:.1f}"
                       if t["solve_mean"] is not None else "---")
            inter.append(BUDGET_TEX[c])
        else:
            nsolved.append("---"); tts.append("---"); inter.append("0")
    rows.append(("Seeds solving in training", nsolved))
    rows.append(("Time-to-solve ($10^3$ steps)", tts))
    rows.append(("Training interactions", inter))

    head1 = " & ".join(["Metric"] + [h1 for _, h1, _ in COLS])
    head2 = " & ".join([""] + [h2 for _, _, h2 in COLS])
    body = "\n".join(f"    {lab} & " + " & ".join(cells) + " \\\\" for lab, cells in rows)
    tex = r"""\begin{table*}[t]
  \centering
  \caption{Nominal performance and control quality. Learned agents: mean
    $\pm$ sample standard deviation across five seeds of the per-seed mean over
    $50$ episodes. Success rate is the fraction of episodes that reach $500$
    steps. KF: Kalman filter designed for $\sigma=0.3$; PPO-DR: PPO trained with
    domain randomization; $4\times$ budget: $2.4\cdot10^{5}$ training steps
    instead of $6\cdot10^{4}$. Best return and success rate in bold; regulation
    errors are ranked (bold) only among controllers that complete at least $90\%$
    of the episodes, since early failures leave the cart no time to drift.}
  \label{tab:main}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{lCOLSPEC}
    \hline
    HEAD1 \\
    HEAD2 \\
    \hline
BODY
    \hline
  \end{tabular}
\end{table*}
""".replace("HEAD1", head1).replace("HEAD2", head2).replace("BODY", body).replace("COLSPEC", "c" * len(COLS))
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    open(os.path.join(ROOT, "paper", "tab_main.tex"), "w").write(tex)


def sweep_value(c, kind, v):
    return C[c][kind]["mean"][G[kind].index(v)], C[c][kind]["std"][G[kind].index(v)]


def stress_table():
    keymap = {("length", 3.0): "length3", ("length", 4.0): "length4", ("noise", 0.2): "noise02",
              ("noise", 0.3): "noise03", ("impulse", 1.0): "impulse10", ("impulse", 1.5): "impulse15"}
    rows = []                         # [label, rms_th, rms_x, *stress values (float), *cells]
    for r in d["lqr_sensitivity"]:
        lab = f"LQR, $Q_{{\\theta}}{{=}}{r['q_theta']:g}$, $R{{=}}{r['r']:g}$"
        if r["q_theta"] == 10.0 and r["r"] == 0.1:
            lab += "$^{*}$"
        vals = [r[keymap[k]] for k in STRESS]
        rows.append((lab, f"{r['rms_theta_deg']:.2f}", f"{r['rms_x_m']:.3f}", vals,
                     [f"{r0(v)}" for v in vals]))
    r1 = next(r for r in d["lqr_sensitivity"] if r["q_theta"] == 10.0 and r["r"] == 1.0)
    for c, lab in (("LQG", "LQG, $R{=}1$, KF matched to $\\sigma$"),
                   ("LQG_fixed", "LQG, $R{=}1$, KF for $\\sigma{=}0.3$")):
        n = C[c]["nominal"]
        vals = [sweep_value(c, *k)[0] for k in STRESS]
        if c == "LQG":
            # without noise the matched filter's gain is the identity, so the
            # noise-free columns are the R=1 law itself: use its unrounded values
            vals = [v if k[0] == "noise" else r1[keymap[k]] for v, k in zip(vals, STRESS)]
        rows.append((lab, f"{n['rms_theta_deg']['mean']:.2f}", f"{n['rms_x_m']['mean']:.3f}", vals,
                     [f"{r0(v)}" for v in vals]))
    for c, lab in (("PPO", "PPO"), ("PPO_240k", "PPO, $4\\times$ budget"), ("PPO_DR", "PPO-DR"),
                   ("PPO_DR_240k", "PPO-DR, $4\\times$ budget"), ("DQN", "DQN")):
        n = C[c]["nominal"]
        st = d["rl_stress"][c]
        vals = [st[keymap[k]]["mean"] for k in STRESS]
        rows.append((lab, f"{n['rms_theta_deg']['mean']:.2f}", f"{n['rms_x_m']['mean']:.3f}", vals,
                     [f"{r0(st[keymap[k]]['mean'])}$\\pm${r0(st[keymap[k]]['std'])}" for k in STRESS]))
    for j in range(len(STRESS)):
        best = max(r0(r[3][j]) for r in rows)
        for r in rows:
            if r0(r[3][j]) == best:
                r[4][j] = f"\\textbf{{{r[4][j]}}}"
    fmt = lambda r: "    " + " & ".join([r[0], r[1], r[2], *r[4]]) + " \\\\"
    body = ("\n".join(fmt(r) for r in rows[:6]) + "\n    \\hline\n"
            + "\n".join(fmt(r) for r in rows[6:8]) + "\n    \\hline\n"
            + "\n".join(fmt(r) for r in rows[8:]))
    tex = r"""\begin{table*}[t]
  \centering
  \caption{Performance--robustness envelope. Regulation metrics under nominal
    dynamics, and mean return at six stress points: pole length scaled by $3$
    and $4$, observation noise $\sigma=0.2$ and $0.3$, impulses of $a=1.0$ and
    $1.5$\,rad/s. LQR rows: all designs of the weight study (nominal $Q$ is
    $\mathrm{diag}(1,1,Q_{\theta},1)$; $^{*}$ is the design used elsewhere in the
    paper). LQG rows: the $R=1$ law acting on a Kalman-filter (KF) estimate, with
    the filter matched to each noise level (identical to the $R=1$ law where there
    is no noise) or fixed for $\sigma=0.3$. Learned
    agents (PPO-DR: domain-randomized training; $4\times$ budget:
    $2.4\cdot10^{5}$ steps): mean $\pm$ sample standard deviation across five
    seeds. Best value per stress column in bold.}
  \label{tab:stress}
  \footnotesize
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{lcccccccc}
    \hline
    & \multicolumn{2}{c}{Nominal regulation} & \multicolumn{2}{c}{Pole length} &
      \multicolumn{2}{c}{Sensor noise} & \multicolumn{2}{c}{Impulses} \\
    Controller & $\mathrm{RMS}_{\theta}$ (deg) & $\mathrm{RMS}_{p}$ (m) & $\times3$ & $\times4$ &
      $\sigma{=}0.2$ & $\sigma{=}0.3$ & $a{=}1.0$ & $a{=}1.5$ \\
    \hline
BODY
    \hline
  \end{tabular}
\end{table*}
""".replace("BODY", body)
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    open(os.path.join(ROOT, "paper", "tab_stress.tex"), "w").write(tex)


if __name__ == "__main__":
    main_table()
    stress_table()
    print("Wrote paper/tab_main.tex and paper/tab_stress.tex")
