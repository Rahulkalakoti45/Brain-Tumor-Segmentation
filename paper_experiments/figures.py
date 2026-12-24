"""Paper figure: one FLAIR slice under each corruption (severity 2), before and after
hybrid filtering, with the ground-truth outline.
    python -m paper_experiments.figures --out results_paper"""
import argparse, json, os
import numpy as np
from paper_experiments import data as D
from paper_experiments.corruptions import CORRUPTIONS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_paper")
    ap.add_argument("--severity", type=int, default=2); a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    split = json.load(open(os.path.join(a.out, "split.json")))
    img, seg, mask = D.load_cached(split["test"][0], os.path.join(a.out, "cache"))
    z = int(np.argmax(seg.sum((1, 2))))
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.8))
    for j, c in enumerate(CORRUPTIONS):
        sev = 0 if c == "clean" else a.severity
        for i, mode in enumerate(["none", "hybrid"]):
            x = D.prepare_slice(img[z], mask[z], D.Filter(mode), c, sev, np.random.default_rng(1))
            ax = axs[i, j]; ax.imshow(x[3], cmap="gray"); ax.contour(seg[z], [0.5], colors="r", linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(c if c == "clean" else f"{c} (sev. {sev})", fontsize=9)
        axs[0, 0].set_ylabel("No filter", fontsize=9); axs[1, 0].set_ylabel("Hybrid filter", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(os.path.join(a.out, f"fig_corruptions.{ext}"), dpi=300)
    print("saved fig_corruptions")

if __name__ == "__main__":
    main()
