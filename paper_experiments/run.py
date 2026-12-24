"""
Paper experiments: Hybrid filtering vs noise augmentation for lightweight
brain-tumour segmentation on limited, low-quality MRI.

Run from the project root:

    python -m paper_experiments.run all --raw data/raw --out results_paper

Steps (each one resumes: finished work is skipped):
    prepare   fixed patient split + cache slices
    train     every condition x seed  (4 conditions x 3 seeds = 12 runs)
    evaluate  every run on the test set, clean + 3 corruptions x 3 severities
    analyze   tables (mean +- std over seeds), Wilcoxon + Holm, figures
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.unet import UNet2D
from paper_experiments import data as D
from paper_experiments.corruptions import CORRUPTIONS, SEVERITIES
from paper_experiments.metrics3d import all_metrics

CONDITIONS = {                 # name: (filter mode, noise augmentation)
    "raw": ("none", False),
    "hybrid": ("hybrid", False),
    "aug": ("none", True),
    "hybrid_aug": ("hybrid", True),
    # ablations (add with --conditions): which half of the hybrid filter matters?
    "bilateral": ("bilateral", False),
    "tophat": ("tophat", False),
}
MAIN = ["raw", "hybrid", "aug", "hybrid_aug"]


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():      # Apple-silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(s):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def new_model():
    return UNet2D(in_channels=4, out_channels=1, base_filters=32, depth=4, dropout=0.1)


def dice_bce(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict_volume(models, x, bs=64):
    """x: (D, C, H, W) numpy -> list of binary masks (D, H, W), one per model."""
    dev = device()
    t = torch.from_numpy(x)
    outs = [[] for _ in models]
    for i in range(0, len(t), bs):
        b = t[i:i + bs].to(dev)
        for k, m in enumerate(models):
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                outs[k].append((torch.sigmoid(m(b).float()) > 0.5).squeeze(1).cpu().numpy())
    return [np.concatenate(o) for o in outs]


def volume_input(img, mask, filt, corruption="clean", severity=0, rng=None):
    return np.stack([D.prepare_slice(img[z], mask[z], filt, corruption, severity, rng)
                     for z in range(len(img))]).astype(np.float32)


# ----------------------------------------------------------------- prepare
def cmd_prepare(a):
    split = D.make_split(a.raw, os.path.join(a.out, "split.json"), a.n_train, a.n_val, a.n_test)
    allp = split["train"] + split["val"] + split["test"]
    for i, p in enumerate(allp):
        D.cache_patient(p, os.path.join(a.out, "cache"))
        print(f"\rcached {i + 1}/{len(allp)}", end="", flush=True)
    print(f"\nsplit: {len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test")
    return split


# ----------------------------------------------------------------- train
def train_one(a, split, cond, seed):
    rdir = os.path.join(a.out, "runs", f"{cond}_seed{seed}")
    if os.path.exists(os.path.join(rdir, "done.json")):
        print(f"[skip] {cond} seed {seed} already trained")
        return
    os.makedirs(rdir, exist_ok=True)
    set_seed(seed)
    mode, aug = CONDITIONS[cond]
    cache = os.path.join(a.out, "cache")
    ds = D.SliceDataset(split["train"], cache, mode, aug, seed)
    g = torch.Generator().manual_seed(seed)
    dev = device()
    model = new_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    filt = D.Filter(mode)
    val = [(p, *D.load_cached(p, cache)) for p in split["val"]]
    val_x = [volume_input(img, mask, filt) for _, img, _, mask in val]
    best, log, t0, bad = -1.0, [], time.time(), 0
    print(f"== train {cond} seed {seed}: {len(ds)} slices, filter={mode}, noise_aug={aug}")
    for ep in range(a.epochs):
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        generator=g, drop_last=True, pin_memory=dev.type == "cuda")
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = dice_bce(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        model.eval()
        vd = np.mean([all_metrics(predict_volume([model], vx)[0], seg, D.SPACING)["dice"]
                      for vx, (_, _, seg, _) in zip(val_x, val)])
        log.append({"epoch": ep + 1, "loss": tot / max(1, len(dl)), "val_dice": float(vd)})
        print(f"  ep {ep + 1:3d}/{a.epochs}  loss {log[-1]['loss']:.4f}  val dice {vd:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
        if vd > best:
            best, bad = vd, 0
            torch.save(model.state_dict(), os.path.join(rdir, "best.pt"))
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                print("  early stop")
                break
    with open(os.path.join(rdir, "done.json"), "w") as f:
        json.dump({"cond": cond, "seed": seed, "best_val_dice": best, "log": log,
                   "train_slices": len(ds), "minutes": (time.time() - t0) / 60}, f, indent=1)


def cmd_train(a):
    split = cmd_prepare(a)
    for seed in a.seeds:
        for cond in a.conditions:
            train_one(a, split, cond, seed)


# ----------------------------------------------------------------- evaluate
def cmd_evaluate(a):
    import pandas as pd
    split = cmd_prepare(a)
    out_csv = os.path.join(a.out, "test_results.csv")
    done = set()
    rows = []
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        rows = old.to_dict("records")
        done = set(zip(old.run, old.patient, old.corruption, old.severity))
    dev = device()
    runs = {}
    for cond in a.conditions:
        for seed in a.seeds:
            ck = os.path.join(a.out, "runs", f"{cond}_seed{seed}", "best.pt")
            if not os.path.exists(ck):
                print(f"[missing] {ck}")
                continue
            m = new_model().to(dev)
            m.load_state_dict(torch.load(ck, map_location=dev))
            runs[f"{cond}_seed{seed}"] = (cond, seed, m.eval())
    by_mode = {}
    for r, (cond, _, _) in runs.items():
        by_mode.setdefault(CONDITIONS[cond][0], []).append(r)
    filters = {mode: D.Filter(mode) for mode in by_mode}
    settings = [("clean", 0)] + [(c, s) for c in CORRUPTIONS[1:] for s in SEVERITIES]
    cache = os.path.join(a.out, "cache")
    t0 = time.time()
    for pi, p in enumerate(split["test"]):
        name = os.path.basename(p)
        img, seg, mask = D.load_cached(p, cache)
        for corr, sev in settings:
            todo = [r for r in runs if (r, name, corr, sev) not in done]
            if not todo:
                continue
            for mode, rnames in by_mode.items():
                rnames = [r for r in rnames if r in todo]
                if not rnames:
                    continue
                # identical corrupted input for every model: rng seeded by patient+setting
                rng = np.random.default_rng((pi, CORRUPTIONS.index(corr), sev))
                x = volume_input(img, mask, filters[mode], corr, sev, rng)
                preds = predict_volume([runs[r][2] for r in rnames], x)
                for r, pr in zip(rnames, preds):
                    cond, seed, _ = runs[r]
                    rows.append({"run": r, "condition": cond, "seed": seed, "patient": name,
                                 "corruption": corr, "severity": sev,
                                 **all_metrics(pr, seg, D.SPACING)})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"evaluated patient {pi + 1}/{len(split['test'])} ({time.time() - t0:.0f}s)", flush=True)
    # filtering cost (ms per 4-channel 128x128 slice)
    cost = {}
    sl = img[len(img) // 2]
    for mode in ["none", "hybrid", "bilateral", "tophat"]:
        f = D.Filter(mode)
        t = time.perf_counter()
        for _ in range(200):
            D.prepare_slice(sl, mask[len(img) // 2], f)
        cost[mode] = (time.perf_counter() - t) / 200 * 1000
    with open(os.path.join(a.out, "filter_cost_ms.json"), "w") as f:
        json.dump(cost, f, indent=1)
    print("filter cost ms/slice:", cost)


# ----------------------------------------------------------------- analyze
def cmd_analyze(a):
    from paper_experiments.analyze import analyze
    analyze(a.out, a.conditions)


def cmd_all(a):
    cmd_train(a)
    cmd_evaluate(a)
    cmd_analyze(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train", "evaluate", "analyze", "all"])
    ap.add_argument("--raw", default="data/raw", help="folder with BraTS2021_xxxxx patient folders")
    ap.add_argument("--out", default="results_paper")
    ap.add_argument("--n_train", type=int, default=50)
    ap.add_argument("--n_val", type=int, default=15)
    ap.add_argument("--n_test", type=int, default=50)
    ap.add_argument("--conditions", nargs="+", default=MAIN, choices=list(CONDITIONS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10, help="early stop on val dice (0 = off)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=0 if sys.platform == "darwin" else 2)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "evaluate": cmd_evaluate,
     "analyze": cmd_analyze, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
