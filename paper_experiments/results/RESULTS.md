# Results

Test patients: 50, seeds: [0, 1, 2], runs: 18.

## Main table (mean ± std over seeds)

| Condition | Dice clean | HD95 clean (mm) | Dice noise | HD95 noise (mm) | Dice bias | HD95 bias (mm) | Dice motion | HD95 motion (mm) | Dice mean_corrupted | HD95 mean_corrupted (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| Raw | 0.853 ± 0.007 | 6.95 ± 0.76 | 0.752 ± 0.018 | 13.13 ± 4.15 | 0.848 ± 0.006 | 7.48 ± 1.57 | 0.842 ± 0.007 | 8.43 ± 2.36 | 0.814 ± 0.003 | 9.68 ± 1.28 |
| Hybrid filter | 0.834 ± 0.006 | 11.66 ± 4.32 | 0.821 ± 0.016 | 10.42 ± 3.00 | 0.827 ± 0.006 | 12.36 ± 5.32 | 0.821 ± 0.007 | 13.92 ± 5.64 | 0.823 ± 0.008 | 12.24 ± 4.64 |
| Noise aug. | 0.840 ± 0.011 | 11.36 ± 1.83 | 0.827 ± 0.011 | 11.04 ± 1.85 | 0.832 ± 0.015 | 12.28 ± 2.44 | 0.824 ± 0.013 | 14.38 ± 2.33 | 0.828 ± 0.013 | 12.57 ± 2.19 |
| Hybrid + aug. | 0.828 ± 0.008 | 9.84 ± 1.77 | 0.816 ± 0.007 | 9.26 ± 1.76 | 0.820 ± 0.009 | 11.21 ± 3.58 | 0.815 ± 0.015 | 12.26 ± 3.30 | 0.817 ± 0.010 | 10.91 ± 2.86 |
| Bilateral only | 0.840 ± 0.009 | 7.56 ± 1.16 | 0.825 ± 0.010 | 7.21 ± 0.84 | 0.834 ± 0.009 | 7.81 ± 1.50 | 0.830 ± 0.008 | 9.49 ± 1.48 | 0.830 ± 0.009 | 8.17 ± 1.26 |
| Top-hat only | 0.839 ± 0.007 | 12.18 ± 2.50 | 0.775 ± 0.007 | 11.05 ± 1.84 | 0.835 ± 0.008 | 13.28 ± 2.79 | 0.822 ± 0.009 | 15.68 ± 2.34 | 0.811 ± 0.006 | 13.34 ± 2.29 |

## Pre-processing cost (ms per 4-channel slice, CPU)

none: 1.22, hybrid: 2.85, bilateral: 2.24, tophat: 1.71

## Paired Wilcoxon tests (Holm-corrected)

| A | B | group | metric | mean_diff(A-B) | n_patients | p | p_holm | significant(0.05) |
|---|---|---|---|---|---|---|---|---|
| hybrid | raw | clean | dice | -0.01823 | 50 | 3.731e-07 | 2.015e-05 | True |
| hybrid | raw | clean | hd95 | 4.713 | 50 | 2.434e-08 | 1.436e-06 | True |
| hybrid | raw | noise | dice | 0.06902 | 50 | 5.07e-06 | 0.0002586 | True |
| hybrid | raw | noise | hd95 | -2.708 | 50 | 0.3777 | 1 | False |
| hybrid | raw | bias | dice | -0.0206 | 50 | 1.908e-08 | 1.145e-06 | True |
| hybrid | raw | bias | hd95 | 4.884 | 50 | 4.315e-10 | 2.805e-08 | True |
| hybrid | raw | motion | dice | -0.02141 | 50 | 8.855e-10 | 5.49e-08 | True |
| hybrid | raw | motion | hd95 | 5.492 | 50 | 2.634e-12 | 1.818e-10 | True |
| hybrid | raw | mean_corrupted | dice | 0.009004 | 50 | 0.2335 | 1 | False |
| hybrid | raw | mean_corrupted | hd95 | 2.556 | 50 | 0.003099 | 0.1023 | False |
| aug | raw | clean | dice | -0.01263 | 50 | 0.0001038 | 0.004568 | True |
| aug | raw | clean | hd95 | 4.405 | 50 | 2.857e-08 | 1.629e-06 | True |
| aug | raw | noise | dice | 0.07478 | 50 | 9.373e-06 | 0.0004593 | True |
| aug | raw | noise | hd95 | -2.091 | 50 | 0.3326 | 1 | False |
| aug | raw | bias | dice | -0.01547 | 50 | 1.297e-05 | 0.0006094 | True |
| aug | raw | bias | hd95 | 4.801 | 50 | 3.882e-10 | 2.562e-08 | True |
| aug | raw | motion | dice | -0.01769 | 50 | 5.07e-06 | 0.0002586 | True |
| aug | raw | motion | hd95 | 5.951 | 50 | 6.338e-11 | 4.246e-09 | True |
| aug | raw | mean_corrupted | dice | 0.01387 | 50 | 0.0693 | 1 | False |
| aug | raw | mean_corrupted | hd95 | 2.887 | 50 | 0.004606 | 0.1474 | False |
| hybrid_aug | raw | clean | dice | -0.0246 | 50 | 4.578e-08 | 2.564e-06 | True |
| hybrid_aug | raw | clean | hd95 | 2.885 | 50 | 6.784e-07 | 3.527e-05 | True |
| hybrid_aug | raw | noise | dice | 0.06395 | 50 | 2.828e-05 | 0.001273 | True |
| hybrid_aug | raw | noise | hd95 | -3.873 | 50 | 0.1208 | 1 | False |
| hybrid_aug | raw | bias | dice | -0.02737 | 50 | 4.315e-10 | 2.805e-08 | True |
| hybrid_aug | raw | bias | hd95 | 3.727 | 50 | 2.434e-08 | 1.436e-06 | True |
| hybrid_aug | raw | motion | dice | -0.02688 | 50 | 4.792e-10 | 3.019e-08 | True |
| hybrid_aug | raw | motion | hd95 | 3.832 | 50 | 5.31e-09 | 3.239e-07 | True |
| hybrid_aug | raw | mean_corrupted | dice | 0.003232 | 50 | 0.7377 | 1 | False |
| hybrid_aug | raw | mean_corrupted | hd95 | 1.229 | 50 | 0.04831 | 1 | False |
| bilateral | raw | clean | dice | -0.01252 | 50 | 0.0003241 | 0.01264 | True |
| bilateral | raw | clean | hd95 | 0.6106 | 50 | 0.01363 | 0.4088 | False |
| bilateral | raw | noise | dice | 0.07308 | 50 | 3.404e-11 | 2.315e-09 | True |
| bilateral | raw | noise | hd95 | -5.916 | 50 | 1.125e-05 | 0.0005398 | True |
| bilateral | raw | bias | dice | -0.01358 | 50 | 0.0002515 | 0.01031 | True |
| bilateral | raw | bias | hd95 | 0.3276 | 50 | 0.03627 | 0.943 | False |
| bilateral | raw | motion | dice | -0.01173 | 50 | 0.0001038 | 0.004568 | True |
| bilateral | raw | motion | hd95 | 1.061 | 50 | 0.02122 | 0.5943 | False |
| bilateral | raw | mean_corrupted | dice | 0.01592 | 50 | 0.0005087 | 0.01933 | True |
| bilateral | raw | mean_corrupted | hd95 | -1.509 | 50 | 0.03627 | 0.943 | False |
| tophat | raw | clean | dice | -0.0139 | 50 | 0.002198 | 0.07693 | False |
| tophat | raw | clean | hd95 | 5.226 | 50 | 3.731e-07 | 2.015e-05 | True |
| tophat | raw | noise | dice | 0.02344 | 50 | 0.1011 | 1 | False |
| tophat | raw | noise | hd95 | -2.077 | 50 | 0.8708 | 1 | False |
| tophat | raw | bias | dice | -0.01291 | 50 | 0.002799 | 0.09518 | False |
| tophat | raw | bias | hd95 | 5.8 | 50 | 1.62e-07 | 8.909e-06 | True |
| tophat | raw | motion | dice | -0.02016 | 50 | 1.69e-05 | 0.0007772 | True |
| tophat | raw | motion | hd95 | 7.254 | 50 | 6.59e-13 | 4.613e-11 | True |
| tophat | raw | mean_corrupted | dice | -0.003213 | 50 | 0.3326 | 1 | False |
| tophat | raw | mean_corrupted | hd95 | 3.659 | 50 | 0.0003108 | 0.01243 | True |
| hybrid_aug | aug | clean | dice | -0.01197 | 50 | 0.0007549 | 0.02718 | True |
| hybrid_aug | aug | clean | hd95 | -1.52 | 50 | 0.7814 | 1 | False |
| hybrid_aug | aug | noise | dice | -0.01083 | 50 | 0.02012 | 0.5835 | False |
| hybrid_aug | aug | noise | hd95 | -1.782 | 50 | 1 | 1 | False |
| hybrid_aug | aug | bias | dice | -0.0119 | 50 | 0.0001779 | 0.007471 | True |
| hybrid_aug | aug | bias | hd95 | -1.074 | 50 | 0.8333 | 1 | False |
| hybrid_aug | aug | motion | dice | -0.00919 | 50 | 0.005237 | 0.1623 | False |
| hybrid_aug | aug | motion | hd95 | -2.12 | 50 | 0.0255 | 0.6885 | False |
| hybrid_aug | aug | mean_corrupted | dice | -0.01064 | 50 | 0.0006984 | 0.02584 | True |
| hybrid_aug | aug | mean_corrupted | hd95 | -1.658 | 50 | 0.4665 | 1 | False |
| hybrid | aug | clean | dice | -0.005599 | 50 | 0.05674 | 1 | False |
| hybrid | aug | clean | hd95 | 0.3079 | 50 | 0.1781 | 1 | False |
| hybrid | aug | noise | dice | -0.005764 | 50 | 0.2223 | 1 | False |
| hybrid | aug | noise | hd95 | -0.6165 | 50 | 0.7018 | 1 | False |
| hybrid | aug | bias | dice | -0.005131 | 50 | 0.03808 | 0.943 | False |
| hybrid | aug | bias | hd95 | 0.08323 | 50 | 0.2335 | 1 | False |
| hybrid | aug | motion | dice | -0.003715 | 50 | 0.1629 | 1 | False |
| hybrid | aug | motion | hd95 | -0.4589 | 50 | 0.7594 | 1 | False |
| hybrid | aug | mean_corrupted | dice | -0.00487 | 50 | 0.07556 | 1 | False |
| hybrid | aug | mean_corrupted | hd95 | -0.3308 | 50 | 0.6597 | 1 | False |

![robustness](fig_robustness.png)