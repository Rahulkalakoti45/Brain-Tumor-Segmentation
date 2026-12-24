"""Runs every experiment inside Kaggle's session limit. Finished work is reused:
attach the previous version's output as an input and run again to continue."""
import glob, json, os, shutil, subprocess, sys, tarfile, time

T0 = time.time()
IN = os.environ.get("K_IN", "/kaggle/input")
OUT = os.environ.get("K_OUT", "/kaggle/working/results")
TMP = os.environ.get("K_TMP", "/kaggle/tmp/brats")
LIMIT_H = float(os.environ.get("K_LIMIT_H", "10.5"))      # stop cleanly before the 12 h cut-off
EXTRA = os.environ.get("K_EXTRA", "").split()              # small settings for the smoke test
SEEDS = [int(s) for s in os.environ.get("K_SEEDS", "0 1 2").split()]
CONDS = ["raw", "hybrid", "aug", "hybrid_aug", "bilateral", "tophat"]
hours = lambda: (time.time() - T0) / 3600


def cli(cmd, *a):
    return [sys.executable, "-u", "-m", "paper_experiments.run", cmd, "--raw", TMP, "--out", OUT, *a, *EXTRA]


def restore():
    prev = glob.glob(os.path.join(IN, "**", "split.json"), recursive=True)
    if prev and not os.path.exists(os.path.join(OUT, "split.json")):
        best = max(prev, key=lambda p: len(glob.glob(os.path.join(os.path.dirname(p), "runs", "*", "done.json"))))
        shutil.copytree(os.path.dirname(best), OUT, dirs_exist_ok=True)
        print("continuing from the previous session")


def get_data():
    sp = os.path.join(OUT, "split.json")
    if os.path.exists(sp):
        s = json.load(open(sp))
        names = [os.path.basename(p) + ".npz" for p in s["train"] + s["val"] + s["test"]]
        if all(os.path.exists(os.path.join(OUT, "cache", n)) for n in names):
            return
    if glob.glob(os.path.join(TMP, "**", "*_seg.nii*"), recursive=True):
        return
    os.makedirs(TMP, exist_ok=True)
    tars = glob.glob(os.path.join(IN, "**", "BraTS2021_Training_Data.tar"), recursive=True)
    if tars:
        print("unpacking BraTS 2021 (several minutes)...", flush=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(TMP, filter="data")
        return
    segs = glob.glob(os.path.join(IN, "**", "BraTS2021_*_seg.nii*"), recursive=True)
    if not segs:
        sys.exit("BraTS data not found. Click 'Add Input' and add dschettler8845/brats-2021-task1")
    for s in segs:                                          # already unpacked by Kaggle
        d = os.path.dirname(s)
        if not os.path.exists(os.path.join(TMP, os.path.basename(d))):
            os.symlink(d, os.path.join(TMP, os.path.basename(d)))


def train_all():
    import torch
    gpus = max(1, torch.cuda.device_count())
    todo = [(c, s) for s in SEEDS for c in CONDS
            if not os.path.exists(os.path.join(OUT, "runs", f"{c}_seed{s}", "done.json"))]
    print(f"{len(todo)} models to train on {gpus} GPU(s)", flush=True)
    active, longest = {}, 1.0
    while todo or active:
        for g in range(gpus):
            if g not in active and todo and hours() + 1.2 * longest < LIMIT_H:
                c, s = todo.pop(0)
                log = open(os.path.join(OUT, f"log_{c}_seed{s}.txt"), "w")
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
                active[g] = (subprocess.Popen(cli("train", "--conditions", c, "--seeds", str(s)),
                                              env=env, stdout=log, stderr=subprocess.STDOUT), c, s, time.time())
                print(f"[{hours():.1f} h] start {c} seed {s}", flush=True)
        if not active:
            return False                                    # out of time
        time.sleep(1)
        for g, (p, c, s, t) in list(active.items()):
            if p.poll() is not None:
                if p.returncode:
                    print(open(os.path.join(OUT, f"log_{c}_seed{s}.txt")).read()[-3000:])
                    for q, *_ in active.values():
                        if q.poll() is None:
                            q.terminate()
                    sys.exit(f"training failed: {c} seed {s}")
                longest = max(longest, (time.time() - t) / 3600)
                best = json.load(open(os.path.join(OUT, "runs", f"{c}_seed{s}", "done.json")))["best_val_dice"]
                print(f"[{hours():.1f} h] done  {c} seed {s}: val Dice {best:.3f} ({(time.time()-t)/60:.0f} min)", flush=True)
                del active[g]
    return True


def main():
    restore()
    os.makedirs(OUT, exist_ok=True)
    get_data()
    subprocess.run(cli("prepare"), check=True)
    again = ("\nNOT FINISHED YET. Save is fine. To continue: Add Input -> Your Work -> "
             "this notebook's output, then Save & Run All again.")
    if not train_all():
        return print(again)
    left = (LIMIT_H + 0.8 - hours()) * 3600
    a = ["--conditions", *CONDS, "--seeds", *map(str, SEEDS)]
    try:
        subprocess.run(cli("evaluate", *a), check=True, timeout=max(1, left))
    except subprocess.TimeoutExpired:
        return print(again)
    subprocess.run(cli("analyze", *a), check=True)
    subprocess.run([sys.executable, "-m", "paper_experiments.figures", "--out", OUT], check=True)
    z = os.path.join(os.path.dirname(OUT), "SEND_THIS_TO_CLAUDE")
    os.makedirs(z, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.*")):
        shutil.copy(f, z)
    for f in glob.glob(os.path.join(OUT, "runs", "*", "done.json")):
        shutil.copy(f, os.path.join(z, os.path.basename(os.path.dirname(f)) + ".json"))
    shutil.make_archive(z, "zip", z)
    print("\nALL FINISHED. Download SEND_THIS_TO_CLAUDE.zip from the Output tab.")


if __name__ == "__main__":
    main()
