"""
Data handling for the paper experiments (BraTS 2021, whole-tumour segmentation).

- Finds patient folders (BraTS2021_xxxxx/*_{t1,t1ce,t2,flair,seg}.nii.gz).
- Makes ONE fixed patient split (train / val / test) that every run shares.
- Caches each patient as resized RAW slices (no normalisation), so corruptions
  can be applied to raw intensities before normalisation and filtering.
- Per-slice pipeline: corrupt (optional) -> mask background -> clip + z-score
  -> filter (none / hybrid / bilateral / tophat).
"""
import glob
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.filtering.hybrid_filter import HybridMRIFilter
from src.filtering.bilateral_filter import BilateralFilterModule
from src.filtering.black_tophat import BlackTopHatFilterModule

from paper_experiments.corruptions import apply_corruption, random_noise_augment

MODALITIES = ["t1", "t1ce", "t2", "flair"]
IMG_SIZE = 128
# BraTS is 1 mm isotropic, 240x240 in-plane -> resized to 128x128.
SPACING = (1.0, 240.0 / IMG_SIZE, 240.0 / IMG_SIZE)  # (D, H, W) in mm


# ----------------------------------------------------------------- patients
def find_patients(raw_dir):
    pats = []
    for d in sorted(glob.glob(os.path.join(raw_dir, "**", "BraTS*"), recursive=True)):
        if not os.path.isdir(d):
            continue
        ok = all(glob.glob(os.path.join(d, f"*_{m}.nii*")) for m in MODALITIES + ["seg"])
        if ok:
            pats.append(d)
    # de-duplicate by folder name
    seen, out = set(), []
    for p in pats:
        n = os.path.basename(p)
        if n not in seen:
            seen.add(n)
            out.append(p)
    return out


def make_split(raw_dir, out_json, n_train=50, n_val=15, n_test=50, split_seed=2027):
    if os.path.exists(out_json):
        with open(out_json) as f:
            return json.load(f)
    pats = find_patients(raw_dir)
    need = n_train + n_val + n_test
    if len(pats) < need:
        raise SystemExit(f"Found {len(pats)} patients in {raw_dir}, need {need}.")
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(pats))
    pick = [pats[i] for i in order[:need]]
    split = {
        "split_seed": split_seed,
        "train": pick[:n_train],
        "val": pick[n_train:n_train + n_val],
        "test": pick[n_train + n_val:],
    }
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(split, f, indent=2)
    return split


# ----------------------------------------------------------------- caching
def _load(path):
    import nibabel as nib
    return np.asarray(nib.load(path).dataobj, dtype=np.float32)


def cache_patient(pdir, cache_dir):
    name = os.path.basename(pdir.rstrip("/"))
    out = os.path.join(cache_dir, name + ".npz")
    if os.path.exists(out):
        return out
    vols = [_load(glob.glob(os.path.join(pdir, f"*_{m}.nii*"))[0]) for m in MODALITIES]
    seg = _load(glob.glob(os.path.join(pdir, "*_seg.nii*"))[0])
    img = np.stack(vols, 0)                      # (C, H, W, D) NIfTI order
    brain = (img > 0).any(0)                     # (H, W, D)
    zs = np.where(brain.any((0, 1)))[0]          # slices that contain brain
    imgs, segs, masks = [], [], []
    for z in zs:
        sl = np.stack([cv2.resize(img[c, :, :, z], (IMG_SIZE, IMG_SIZE),
                                  interpolation=cv2.INTER_AREA) for c in range(4)], 0)
        imgs.append(sl)
        segs.append(cv2.resize((seg[:, :, z] > 0).astype(np.uint8), (IMG_SIZE, IMG_SIZE),
                               interpolation=cv2.INTER_NEAREST))
        masks.append(cv2.resize(brain[:, :, z].astype(np.uint8), (IMG_SIZE, IMG_SIZE),
                                interpolation=cv2.INTER_NEAREST))
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(out, img=np.stack(imgs).astype(np.float16),   # (D, C, H, W)
                        seg=np.stack(segs), mask=np.stack(masks))
    return out


def load_cached(pdir, cache_dir):
    d = np.load(cache_patient(pdir, cache_dir))
    return d["img"].astype(np.float32), d["seg"], d["mask"].astype(bool)


# ----------------------------------------------------------------- per-slice pipeline
def normalise(sl, mask):
    """clip 0.5-99.5 percentile + z-score inside brain; background = 0."""
    out = np.zeros_like(sl, dtype=np.float32)
    if not mask.any():
        return out
    for c in range(sl.shape[0]):
        v = sl[c][mask]
        lo, hi = np.percentile(v, (0.5, 99.5))
        v = np.clip(v, lo, hi)
        sd = v.std()
        out[c][mask] = (v - v.mean()) / (sd if sd > 1e-6 else 1.0)
    return out


class Filter:
    """mode: none | hybrid | bilateral | tophat (same parameters as the project)."""
    def __init__(self, mode):
        self.mode = mode
        self.hybrid = HybridMRIFilter(bilateral_d=5, sigma_color=75.0, sigma_space=75.0,
                                      kernel_size=5, kernel_shape="ellipse", alpha=0.5)
        self.bil = BilateralFilterModule(d=5, sigma_color=75.0, sigma_space=75.0)
        self.toph = BlackTopHatFilterModule(kernel_size=5, kernel_shape="ellipse")

    def __call__(self, x):
        if self.mode == "none":
            return x
        if self.mode == "hybrid":
            return self.hybrid(x)
        if self.mode == "bilateral":
            return np.stack([self.bil.apply(c) for c in x]).astype(np.float32)
        if self.mode == "tophat":  # original + 0.5 * black top-hat, no smoothing
            return np.stack([c + 0.5 * self.toph.apply(c) for c in x]).astype(np.float32)
        raise ValueError(self.mode)


def prepare_slice(raw, mask, filt, corruption="clean", severity=0, rng=None, noise_aug=False):
    x = raw
    if corruption != "clean" and severity > 0:
        x = apply_corruption(x, corruption, severity, rng, mask)
    if noise_aug:
        x = random_noise_augment(x, rng, mask)
    x = x * mask[None]               # skull-stripping removes signal outside brain
    x = normalise(x, mask)
    return filt(x)


# ----------------------------------------------------------------- training dataset
class SliceDataset(Dataset):
    def __init__(self, patients, cache_dir, filter_mode, noise_aug, seed, neg_ratio=0.5):
        self.vols = []
        for p in patients:  # keep float16 in RAM (half the memory)
            img, seg, mask = load_cached(p, cache_dir)
            self.vols.append((img.astype(np.float16), seg, mask))
        rng = np.random.default_rng(seed)
        self.index = []
        for pi, (_, seg, mask) in enumerate(self.vols):
            pos = [z for z in range(len(seg)) if seg[z].any()]
            neg = [z for z in range(len(seg)) if not seg[z].any() and mask[z].sum() > 500]
            k = min(len(neg), int(round(neg_ratio * len(pos))) or 1)
            neg = list(rng.choice(neg, k, replace=False)) if neg else []
            self.index += [(pi, z) for z in pos + neg]
        self.filter_mode = filter_mode
        self.noise_aug = noise_aug
        self.seed = seed
        self.filt = None
        self.epoch = 0

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self.filt is None:
            self.filt = Filter(self.filter_mode)
        pi, z = self.index[i]
        img, seg, mask = self.vols[pi]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        x = prepare_slice(img[z].astype(np.float32), mask[z], self.filt, rng=rng, noise_aug=self.noise_aug)
        y = seg[z].astype(np.float32)
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        if rng.random() < 0.5:
            x, y = x[:, ::-1, :], y[::-1, :]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))[None]
