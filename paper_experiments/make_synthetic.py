"""Makes small fake BraTS-style patients so the whole pipeline can be smoke-tested
in minutes, before downloading the real data. NOT for any reported result."""
import os, sys
import numpy as np
import nibabel as nib

def make(out, n=12, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        name = f"BraTS2021_SYN{i:03d}"
        d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
        H, W, Z = 120, 120, 24
        y, x, z = np.meshgrid(np.arange(H), np.arange(W), np.arange(Z), indexing="ij")
        brain = ((y - 60) / 50) ** 2 + ((x - 60) / 42) ** 2 + ((z - 12) / 14) ** 2 < 1
        c = rng.integers(40, 80, 3); r = rng.integers(6, 14)
        tum = ((y - c[0]) ** 2 + (x - c[1]) ** 2 + ((z - 12) * 2) ** 2) < r ** 2
        seg = (tum & brain).astype(np.uint8) * 2
        aff = np.eye(4)
        for k, (b, t) in enumerate([(400, 250), (450, 700), (600, 500), (350, 650)]):
            v = brain * (b + rng.normal(0, 20, brain.shape)) + tum * brain * (t - b)
            nib.save(nib.Nifti1Image(v.astype(np.float32), aff),
                     os.path.join(d, f"{name}_{['t1','t1ce','t2','flair'][k]}.nii.gz"))
        nib.save(nib.Nifti1Image(seg, aff), os.path.join(d, f"{name}_seg.nii.gz"))

if __name__ == "__main__":
    make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
