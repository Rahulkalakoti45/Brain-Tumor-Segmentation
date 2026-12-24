"""
Turns test_results.csv into the paper's tables, statistics and figures.

Outputs (in the results folder):
  table_main.csv / .md     Dice and HD95 per condition: clean, noise, bias, motion, mean-corrupted
                           (mean +- std over the 3 training seeds)
  table_severity.csv       Dice for every corruption x severity
  stats_wilcoxon.csv       paired Wilcoxon signed-rank tests across test patients, Holm-corrected
  fig_robustness.png/.pdf  Dice vs severity, one panel per corruption
  RESULTS.md               everything above in one readable file
"""
import json
import os

import numpy as np
import pandas as pd

LABEL = {"raw": "Raw", "hybrid": "Hybrid filter", "aug": "Noise aug.",
         "hybrid_aug": "Hybrid + aug.", "bilateral": "Bilateral only", "tophat": "Top-hat only"}
GROUPS = ["clean", "noise", "bias", "motion"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def md_table(d, nd=4):
    def f(v):
        return f"{v:.{nd}g}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def fmt(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def analyze(out, conditions):
    from scipy.stats import wilcoxon
    df = pd.read_csv(os.path.join(out, "test_results.csv"))
    conditions = [c for c in conditions if c in set(df.condition)]
    df["group"] = df.corruption
    # 1) per run: mean over patients (corrupted groups averaged over severities)
    per_run = df.groupby(["condition", "seed", "group"])[["dice", "hd95"]].mean().reset_index()
    corr = df[df.corruption != "clean"].groupby(["condition", "seed"])[["dice", "hd95"]].mean().reset_index()
    corr["group"] = "mean_corrupted"
    per_run = pd.concat([per_run, corr])
    # 2) across seeds
    agg = per_run.groupby(["condition", "group"]).agg(
        dice_mean=("dice", "mean"), dice_std=("dice", "std"),
        hd95_mean=("hd95", "mean"), hd95_std=("hd95", "std")).reset_index().fillna(0)
    cols = GROUPS + ["mean_corrupted"]
    rows = []
    for c in conditions:
        r = {"Condition": LABEL.get(c, c)}
        for g in cols:
            q = agg[(agg.condition == c) & (agg.group == g)]
            if len(q):
                r[f"Dice {g}"] = fmt(q.dice_mean.iloc[0], q.dice_std.iloc[0])
                r[f"HD95 {g} (mm)"] = fmt(q.hd95_mean.iloc[0], q.hd95_std.iloc[0], 2)
        rows.append(r)
    main = pd.DataFrame(rows)
    main.to_csv(os.path.join(out, "table_main.csv"), index=False)

    sev = df.groupby(["condition", "seed", "corruption", "severity"]).dice.mean().reset_index()
    sev = sev.groupby(["condition", "corruption", "severity"]).dice.agg(["mean", "std"]).reset_index().fillna(0)
    sev.to_csv(os.path.join(out, "table_severity.csv"), index=False)

    # 3) statistics: per patient, average over seeds (and severities), paired tests
    pp = df.groupby(["condition", "patient", "group"])[["dice", "hd95"]].mean().reset_index()
    ppc = df[df.corruption != "clean"].groupby(["condition", "patient"])[["dice", "hd95"]].mean().reset_index()
    ppc["group"] = "mean_corrupted"
    pp = pd.concat([pp, ppc])
    pairs = [(c, "raw") for c in conditions if c != "raw"]
    if "hybrid_aug" in conditions and "aug" in conditions:
        pairs.append(("hybrid_aug", "aug"))
    if "hybrid" in conditions and "aug" in conditions:
        pairs.append(("hybrid", "aug"))
    st = []
    for a_, b_ in pairs:
        for g in cols:
            for met in ["dice", "hd95"]:
                A = pp[(pp.condition == a_) & (pp.group == g)].set_index("patient")[met]
                B = pp[(pp.condition == b_) & (pp.group == g)].set_index("patient")[met]
                idx = A.index.intersection(B.index)
                if len(idx) < 5:
                    continue
                diff = (A[idx] - B[idx]).values
                p = 1.0 if np.allclose(diff, 0) else wilcoxon(A[idx], B[idx]).pvalue
                st.append({"A": a_, "B": b_, "group": g, "metric": met,
                           "mean_diff(A-B)": float(diff.mean()), "n_patients": len(idx), "p": p})
    st = pd.DataFrame(st)
    if len(st):
        st["p_holm"] = holm(st.p.values)
        st["significant(0.05)"] = st.p_holm < 0.05
    st.to_csv(os.path.join(out, "stats_wilcoxon.csv"), index=False)

    # 4) figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    marks = {"raw": "o", "hybrid": "s", "aug": "^", "hybrid_aug": "D", "bilateral": "v", "tophat": "x"}
    for ax, cname in zip(axs, ["noise", "bias", "motion"]):
        for c in conditions:
            clean = sev[(sev.condition == c) & (sev.corruption == "clean")]
            q = sev[(sev.condition == c) & (sev.corruption == cname)].sort_values("severity")
            xs = [0] + list(q.severity)
            ys = list(clean["mean"]) + list(q["mean"])
            es = list(clean["std"]) + list(q["std"])
            ax.errorbar(xs, ys, yerr=es, marker=marks.get(c, "o"), ms=4, capsize=2,
                        lw=1.2, label=LABEL.get(c, c))
        ax.set_title({"noise": "Rician noise (seen in aug.)", "bias": "Bias field (unseen)",
                      "motion": "Motion ghosting (unseen)"}[cname], fontsize=9)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("Severity")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Whole-tumor Dice")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_robustness.{ext}"), dpi=300)

    # 5) report
    lines = ["# Results", "",
             f"Test patients: {df.patient.nunique()}, seeds: {sorted(int(s) for s in df.seed.unique())}, "
             f"runs: {df.run.nunique()}.", "",
             "## Main table (mean ± std over seeds)", "", md_table(main), ""]
    cost_f = os.path.join(out, "filter_cost_ms.json")
    if os.path.exists(cost_f):
        cost = json.load(open(cost_f))
        lines += ["## Pre-processing cost (ms per 4-channel slice, CPU)", "",
                  ", ".join(f"{k}: {v:.2f}" for k, v in cost.items()), ""]
    lines += ["## Paired Wilcoxon tests (Holm-corrected)", "",
              md_table(st) if len(st) else "(not enough patients)", "",
              "![robustness](fig_robustness.png)"]
    with open(os.path.join(out, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:8]))
    print(f"\nWrote tables, stats and figure to {out}")
