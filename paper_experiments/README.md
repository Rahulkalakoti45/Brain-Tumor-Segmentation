# Paper experiments

**Paper:** Hybrid Filtering versus Noise Augmentation for Lightweight Brain Tumor Segmentation on Limited, Low-Quality MRI

## Results
Whole-tumour Dice on 50 held-out BraTS 2021 patients (mean over 3 seeds):

| Pipeline | Clean | Rician noise | Bias field | Motion ghosting |
|---|---|---|---|---|
| Raw (no filter) | **0.853** | 0.752 | **0.848** | **0.842** |
| Hybrid filter | 0.834 | 0.821 | 0.827 | 0.821 |
| Noise augmentation | 0.840 | **0.827** | 0.832 | 0.824 |
| Hybrid + augmentation | 0.828 | 0.816 | 0.820 | 0.815 |
| Bilateral only (ablation) | 0.840 | 0.825 | 0.834 | 0.830 |
| Top-hat only (ablation) | 0.839 | 0.775 | 0.835 | 0.822 |

The filter and the augmentation both help when scans are noisy, and both lower accuracy slightly otherwise.
Full tables and statistical tests are in [`results/RESULTS.md`](results/RESULTS.md); every per-patient score is in
`results/test_results.csv`; the patient IDs are in `results/patient_split.json`.

## How to run
BraTS data are **not** included. Get them from the BraTS organisers or a Kaggle mirror, under their terms.

**On Kaggle (how the paper's results were made):** import `Kaggle_Paper_Experiments.ipynb`, add the dataset
`dschettler8845/brats-2021-task1`, choose *GPU T4 x2*, then *Save & Run All*. It took 4 h 15 min.

**On your own GPU**, from the project root:

    pip install -r requirements.txt
    python -m paper_experiments.run all --raw data/raw --out results_paper --conditions raw hybrid aug hybrid_aug bilateral tophat

To redo only the tables and tests from the saved scores:

    python -m paper_experiments.run analyze --out paper_experiments/results --conditions raw hybrid aug hybrid_aug bilateral tophat

The hybrid-versus-augmentation test was added to `analyze.py` after the Kaggle run, so the notebook's own output has
60 tests and `results/stats_wilcoxon.csv` has 70. No conclusion changed. The split is reproduced by seed 2027 only when
all BraTS 2021 training patients are present.

## Settings
| Item | Setting |
|---|---|
| Data | BraTS 2021, 50 train / 15 val / 50 test patients, chosen once (seed 2027) and shared by all runs |
| Target | whole tumour (all labels > 0) |
| Input | 4 modalities, axial slices resized 240→128 (1.875 mm in-plane) |
| Normalisation | per slice, inside the brain: clip 0.5–99.5 percentile, then z-score |
| Hybrid filter | bilateral (d=5, σc=σs=75) → black top-hat (5×5 ellipse); output = bilateral + 0.5·top-hat |
| Noise augmentation | Rician noise, p=0.5, σ ~ U(0.005, 0.08)·P99 |
| Model | 2D U-Net, 32 base filters, depth 4, about 7.8 M parameters |
| Training | Dice+BCE loss, AdamW (lr 3e-4, wd 1e-4), cosine schedule, batch 32, up to 40 epochs, best validation Dice checkpoint, early stop after 10 epochs; all tumour slices plus 0.5× as many non-tumour slices; random flips |
| Conditions | raw · hybrid · aug · hybrid+aug (ablations: bilateral-only, top-hat-only) × seeds 0, 1, 2 |
| Test corruptions | clean; Rician noise (σ = 3/6/10 % of P99, seen in training); bias field (3rd-order polynomial, 0.3/0.6/0.9, **unseen**); motion ghosting (k-space lines every 8/6/4 attenuated by 0.4/0.6/0.8, **unseen**) |
| Metrics | 3D per-patient Dice, IoU, sensitivity, precision and **true HD95** (95th-percentile surface distance, mm) |
| Statistics | mean ± std over seeds; paired Wilcoxon signed-rank over the 50 test patients, Holm-corrected (70 tests) |

Every model sees exactly the same corrupted test scans, because the random generator is seeded by patient and setting. That keeps the comparison fair.

`make_synthetic.py` makes fake data for the smoke test only. **Never report its numbers.**
