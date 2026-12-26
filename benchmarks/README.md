# Benchmarks

rampboost against five other models on 206 public datasets, with the code to run everything again.

The datasets, folds, scores and counting rules below were fixed on 2026-12-25, before any score of this version. A pilot (one fold of twenty datasets: the ten of `run.py --pilot`, and ten more with EBM and rampboost only) then led to four changes: a stop after 4 hours for a fit that is stuck, a second run, alone, for a fit that was too slow next to others, a call of Kumo Tabular that needs less memory, and the time estimate.

## Results

- Full mode scores close to XGBoost, LightGBM and EBM in regression and in binary classification, and behind Kumo Tabular. Chance alone could explain its counts against the first three.
- On the 76 regression datasets simulated with the formulas of Friedman and Strogatz, full mode is ahead of XGBoost, LightGBM and EBM, and level with Kumo Tabular or behind it. rampboost is built for such smooth targets, so this says little about other data.
- Compact mode scores a little lower than full mode, and much lower on a few datasets, such as `monk2`.
- One fit takes much longer than one fit of XGBoost, in both modes. On the datasets of the two main tables, full mode used about 9 times the CPU time of XGBoost, tuning included.
- This is not an independent test: see [the limits of these numbers](#before-you-use-these-numbers).

Each cell counts the datasets where rampboost was better / tied / worse. The sign test
gives the probability of counts at least this uneven if both models were equally good,
without the ties. Above 0.05, the counts do not show which model is better.

### Regression: 52 datasets, R²

|  | vs linear model | vs XGBoost | vs LightGBM | vs EBM | vs Kumo Tabular |
|---|---|---|---|---|---|
| Full mode | 36 / 6 / 10 | 24 / 16 / 12 | 26 / 13 / 13 | 23 / 14 / 15 | 4 / 18 / 30 |
| Compact mode | 34 / 4 / 14 | 23 / 7 / 22 | 22 / 9 / 21 | 15 / 11 / 26 | 3 / 6 / 43 |
| Full mode, the 48 not simulated | 33 / 5 / 10 | 21 / 16 / 11 | 23 / 13 / 12 | 20 / 13 / 15 | 4 / 15 / 29 |
| Compact mode, the 48 not simulated | 31 / 3 / 14 | 20 / 7 / 21 | 19 / 9 / 20 | 12 / 10 / 26 | 3 / 6 / 39 |
| Full mode, the 2 not used to develop | 2 / 0 / 0 | 0 / 1 / 1 | 0 / 1 / 1 | 2 / 0 / 0 | 0 / 0 / 2 |
| Compact mode, the 2 not used to develop | 2 / 0 / 0 | 0 / 0 / 2 | 0 / 0 / 2 | 1 / 0 / 1 | 0 / 0 / 2 |
| Full mode, median difference | +0.045 | +0.004 | +0.006 | +0.001 | -0.009 |
| Compact mode, median difference | +0.028 | -0.001 | +0.000 | -0.004 | -0.025 |
| Full mode, sign test | < 0.001 | 0.065 | 0.053 | 0.256 | < 0.001 |
| Compact mode, sign test | 0.006 | 1.000 | 1.000 | 0.117 | < 0.001 |

Datasets that rampboost did not finish, counted as worse than each model that did: 0 in full mode, 0 in compact mode.

From full to compact mode, R² changed by -0.008 in the median.
For 80% of the datasets, the change was between -0.045 and +0.001.

### Simulated regression: 76 datasets, R²

|  | vs linear model | vs XGBoost | vs LightGBM | vs EBM | vs Kumo Tabular |
|---|---|---|---|---|---|
| Full mode | 75 / 1 / 0 | 75 / 1 / 0 | 73 / 3 / 0 | 73 / 3 / 0 | 4 / 42 / 30 |
| Compact mode | 75 / 1 / 0 | 74 / 1 / 1 | 72 / 3 / 1 | 68 / 5 / 3 | 0 / 16 / 60 |
| Full mode, median difference | +0.704 | +0.070 | +0.058 | +0.061 | -0.003 |
| Compact mode, median difference | +0.691 | +0.054 | +0.046 | +0.046 | -0.013 |
| Full mode, sign test | < 0.001 | < 0.001 | < 0.001 | < 0.001 | < 0.001 |
| Compact mode, sign test | < 0.001 | < 0.001 | < 0.001 | < 0.001 | < 0.001 |

Datasets that rampboost did not finish, counted as worse than each model that did: 0 in full mode, 0 in compact mode.

From full to compact mode, R² changed by -0.009 in the median.
For 80% of the datasets, the change was between -0.042 and -0.002.

### Binary classification: 78 datasets, macro F1

|  | vs linear model | vs XGBoost | vs LightGBM | vs EBM | vs Kumo Tabular |
|---|---|---|---|---|---|
| Full mode | 45 / 15 / 18 | 31 / 23 / 24 | 22 / 29 / 27 | 27 / 29 / 21 | 12 / 22 / 43 |
| Compact mode | 41 / 15 / 22 | 25 / 19 / 34 | 17 / 21 / 40 | 19 / 21 / 37 | 8 / 18 / 51 |
| Full mode, the 54 not simulated | 26 / 13 / 15 | 22 / 13 / 19 | 13 / 19 / 22 | 14 / 21 / 18 | 9 / 12 / 32 |
| Compact mode, the 54 not simulated | 24 / 13 / 17 | 20 / 11 / 23 | 12 / 13 / 29 | 11 / 13 / 29 | 5 / 12 / 36 |
| Full mode, the 12 not used to develop | 7 / 4 / 1 | 3 / 7 / 2 | 1 / 8 / 3 | 2 / 8 / 2 | 0 / 7 / 4 |
| Compact mode, the 12 not used to develop | 7 / 5 / 0 | 2 / 6 / 4 | 0 / 6 / 6 | 0 / 6 / 6 | 0 / 3 / 8 |
| Full mode, median difference | +0.016 | +0.000 | +0.000 | +0.000 | -0.009 |
| Compact mode, median difference | +0.008 | +0.000 | -0.006 | -0.003 | -0.016 |
| Full mode, sign test | < 0.001 | 0.419 | 0.568 | 0.471 | < 0.001 |
| Compact mode, sign test | 0.023 | 0.298 | 0.003 | 0.022 | < 0.001 |

Datasets not counted, because the other model has no score: 1 for EBM, 1 for Kumo Tabular.
Datasets that rampboost did not finish, counted as worse than each model that did: 1 in full mode, 0 in compact mode.

From full to compact mode, macro F1 changed by +0.000 in the median.
For 80% of the datasets, the change was between -0.032 and +0.002.

### Fits without a score: 10 of 5768

| Model | Dataset | Folds | Reason |
|---|---|---|---|
| ebm | clean1 | 0 1 2 3 | more than 3600 s of CPU time |
| kumo | coil2000 | 0 1 2 3 | more than 16 GB of memory |
| rampboost | coil2000 | 0 2 | more than 3600 s of CPU time |

### Training time and memory of one fit, on one core of an Intel(R) Core(TM) Ultra 7 155H

- XGBoost and EBM run once with default settings, without tuning. The scores above are
  those of a tuned XGBoost, which fits 51 models.
- A fit under one minute is run three times, and the median is shown.
- `friedman` is `make_friedman1` of scikit-learn, a simulated regression, and
  `classification` is its `make_classification`, two simulated classes. The name gives
  rows x columns. `spambase` is a table of PMLB: spam emails, two classes.

| Data | Model | Seconds | Peak memory (GB) | Runs |
|---|---|---|---|---|
| friedman-1000x10 | rampboost-compact | 5.7 | 0.39 | 3 |
| friedman-1000x10 | rampboost | 49 | 0.51 | 3 |
| friedman-1000x10 | xgboost | 0.1 | 0.16 | 3 |
| friedman-1000x10 | ebm | 45 | 0.20 | 3 |
| spambase-3450x57 | rampboost-compact | 22 | 1.08 | 3 |
| spambase-3450x57 | rampboost | 556 | 1.72 | 1 |
| spambase-3450x57 | xgboost | 0.1 | 0.17 | 3 |
| spambase-3450x57 | ebm | 153 | 0.33 | 1 |
| friedman-8000x10 | rampboost-compact | 23 | 0.37 | 3 |
| friedman-8000x10 | rampboost | 82 | 0.51 | 1 |
| friedman-8000x10 | xgboost | 0.1 | 0.16 | 3 |
| friedman-8000x10 | ebm | 52 | 0.20 | 3 |
| friedman-8000x50 | rampboost-compact | 72 | 1.19 | 1 |
| friedman-8000x50 | rampboost | 544 | 1.53 | 1 |
| friedman-8000x50 | xgboost | 0.7 | 0.18 | 3 |
| friedman-8000x50 | ebm | 244 | 0.42 | 1 |
| classification-50000x20 | rampboost-compact | 79 | 2.57 | 1 |
| classification-50000x20 | rampboost | 1,273 | 3.27 | 1 |
| classification-50000x20 | xgboost | 0.6 | 0.19 | 3 |
| classification-50000x20 | ebm | 197 | 0.26 | 1 |
| friedman-10000x20 | rampboost | 76 | 0.80 | 1 |
| friedman-50000x20 | rampboost | 421 | 3.33 | 1 |

### Every dataset

<details>
<summary>Show the 206 datasets</summary>

Median of the 4 folds. A dash means that at least one fold has no score.

**Regression, R²**

| Dataset | Rows | Columns | Used to develop | Full mode | Compact mode | linear model | XGBoost | LightGBM | EBM | Kumo Tabular |
|---|---|---|---|---|---|---|---|---|---|---|
| 1027_ESL | 488 | 30 | yes | 0.835 | 0.789 | 0.835 | 0.822 | 0.813 | 0.840 | 0.841 |
| 1028_SWD | 1000 | 21 | yes | 0.410 | 0.396 | 0.421 | 0.412 | 0.421 | 0.425 | 0.419 |
| 1029_LEV | 1000 | 16 | yes | 0.582 | 0.582 | 0.581 | 0.554 | 0.563 | 0.582 | 0.576 |
| 1030_ERA | 1000 | 4 | yes | 0.376 | 0.362 | 0.381 | 0.373 | 0.373 | 0.384 | 0.386 |
| 1089_USCrime | 47 | 13 | yes | 0.827 | 0.848 | 0.768 | 0.835 | 0.816 | 0.785 | 0.867 |
| 1096_FacultySalaries | 50 | 4 | yes | 0.527 | 0.561 | 0.767 | 0.656 | 0.629 | 0.693 | 0.879 |
| 1199_BNG_echoMonths | 17496 | 9 | yes | 0.467 | 0.464 | 0.440 | 0.479 | 0.479 | 0.463 | 0.490 |
| 192_vineyard | 52 | 2 | yes | 0.592 | 0.572 | 0.546 | 0.386 | 0.377 | 0.648 | 0.684 |
| 197_cpu_act | 8192 | 21 | yes | 0.986 | 0.983 | 0.725 | 0.985 | 0.986 | 0.985 | 0.990 |
| 201_pol | 15000 | 26 | no | 0.989 | 0.961 | 0.469 | 0.989 | 0.990 | 0.950 | 0.998 |
| 210_cloud | 108 | 7 | yes | 0.778 | 0.796 | 0.811 | 0.763 | 0.795 | 0.811 | 0.794 |
| 218_house_8L | 22784 | 8 | yes | 0.707 | 0.663 | 0.377 | 0.705 | 0.705 | 0.683 | 0.742 |
| 225_puma8NH | 8192 | 8 | yes | 0.686 | 0.684 | 0.366 | 0.676 | 0.678 | 0.678 | 0.691 |
| 227_cpu_small | 8192 | 12 | yes | 0.979 | 0.975 | 0.714 | 0.979 | 0.980 | 0.978 | 0.984 |
| 228_elusage | 55 | 2 | yes | 0.778 | 0.772 | 0.743 | 0.733 | 0.711 | 0.778 | 0.798 |
| 229_pwLinear | 200 | 19 | yes | 0.847 | 0.836 | 0.713 | 0.829 | 0.818 | 0.756 | 0.847 |
| 230_machine_cpu | 209 | 6 | yes | 0.903 | 0.886 | 0.817 | 0.865 | 0.781 | 0.908 | 0.915 |
| 294_satellite_image | 6435 | 36 | no | 0.899 | 0.868 | 0.697 | 0.909 | 0.907 | 0.887 | 0.939 |
| 4544_GeographicalOriginalofMusic | 1059 | 117 | yes | 0.796 | 0.760 | 0.789 | 0.749 | 0.741 | 0.729 | 0.810 |
| 485_analcatdata_vehicle | 48 | 8 | yes | 0.699 | 0.688 | 0.663 | 0.746 | 0.732 | 0.736 | 0.918 |
| 503_wind | 6574 | 14 | yes | 0.805 | 0.787 | 0.760 | 0.800 | 0.798 | 0.797 | 0.829 |
| 505_tecator | 240 | 124 | yes | 0.999 | 0.996 | 0.994 | 0.994 | 0.994 | 0.986 | 0.999 |
| 519_vinnie | 380 | 4 | yes | 0.757 | 0.754 | 0.766 | 0.741 | 0.734 | 0.757 | 0.764 |
| 522_pm10 | 500 | 7 | yes | 0.337 | 0.303 | 0.156 | 0.421 | 0.437 | 0.408 | 0.504 |
| 523_analcatdata_neavote | 100 | 4 | yes | 0.940 | 0.946 | 0.934 | 0.945 | 0.945 | 0.933 | 0.942 |
| 527_analcatdata_election2000 | 67 | 14 | yes | 0.964 | 0.906 | 0.999 | 0.863 | 0.697 | 0.866 | 0.985 |
| 529_pollen | 3848 | 4 | yes | 0.793 | 0.790 | 0.792 | 0.771 | 0.770 | 0.785 | 0.795 |
| 537_houses | 20640 | 8 | yes | 0.825 | 0.790 | 0.633 | 0.843 | 0.843 | 0.829 | 0.894 |
| 542_pollution | 60 | 15 | yes | 0.501 | 0.439 | 0.612 | 0.421 | 0.408 | 0.521 | 0.639 |
| 547_no2 | 500 | 7 | yes | 0.583 | 0.573 | 0.499 | 0.613 | 0.603 | 0.606 | 0.682 |
| 556_analcatdata_apnea2 | 475 | 9 | yes | 0.901 | 0.896 | 0.292 | 0.911 | 0.901 | 0.879 | 0.898 |
| 557_analcatdata_apnea1 | 475 | 9 | yes | 0.877 | 0.878 | 0.294 | 0.896 | 0.892 | 0.887 | 0.911 |
| 560_bodyfat | 252 | 14 | yes | 0.969 | 0.953 | 0.981 | 0.965 | 0.961 | 0.951 | 0.971 |
| 561_cpu | 209 | 7 | yes | 0.974 | 0.869 | 0.857 | 0.960 | 0.751 | 0.947 | 0.980 |
| 562_cpu_small | 8192 | 12 | yes | 0.979 | 0.975 | 0.714 | 0.979 | 0.980 | 0.978 | 0.984 |
| 573_cpu_act | 8192 | 21 | yes | 0.986 | 0.983 | 0.725 | 0.985 | 0.986 | 0.985 | 0.990 |
| 574_house_16H | 22784 | 16 | yes | 0.664 | 0.613 | 0.254 | 0.661 | 0.672 | 0.624 | 0.767 |
| 659_sleuth_ex1714 | 47 | 7 | yes | 0.709 | 0.693 | 0.724 | 0.709 | 0.680 | 0.780 | 0.764 |
| 663_rabe_266 | 120 | 10 | yes | 0.998 | 0.993 | 0.985 | 0.986 | 0.986 | 0.995 | 0.999 |
| 665_sleuth_case2002 | 147 | 6 | yes | 0.324 | 0.311 | 0.263 | 0.275 | 0.322 | 0.281 | 0.291 |
| 666_rmftsa_ladata | 508 | 10 | yes | 0.672 | 0.623 | 0.587 | 0.616 | 0.576 | 0.617 | 0.674 |
| 678_visualizing_environmental | 111 | 3 | yes | 0.381 | 0.356 | 0.369 | 0.200 | 0.197 | 0.316 | 0.354 |
| 687_sleuth_ex1605 | 62 | 5 | yes | 0.573 | 0.572 | 0.511 | 0.451 | 0.544 | 0.604 | 0.618 |
| 690_visualizing_galaxy | 323 | 4 | yes | 0.973 | 0.969 | 0.892 | 0.973 | 0.970 | 0.974 | 0.975 |
| 695_chatfield_4 | 235 | 12 | yes | 0.839 | 0.833 | 0.850 | 0.752 | 0.787 | 0.816 | 0.840 |
| 706_sleuth_case1202 | 93 | 9 | yes | 0.613 | 0.635 | 0.604 | 0.339 | 0.547 | 0.572 | 0.589 |
| 712_chscase_geyser1 | 222 | 2 | yes | 0.769 | 0.765 | 0.768 | 0.751 | 0.730 | 0.772 | 0.771 |
| auto_insurance_losses | 159 | 37 | yes | 0.651 | 0.642 | 0.502 | 0.648 | 0.698 | 0.691 | 0.817 |
| auto_insurance_price | 193 | 39 | yes | 0.932 | 0.907 | 0.887 | 0.929 | 0.921 | 0.920 | 0.957 |
| nikuradse_1 | 362 | 2 | yes | 0.999 | 0.999 | 0.652 | 0.931 | 0.998 | 0.998 | 0.999 |
| nikuradse_2 | 362 | 1 | yes | 0.972 | 0.965 | -0.032 | 0.956 | 0.957 | 0.966 | 0.970 |
| solar_flare | 1066 | 21 | yes | 0.117 | 0.117 | 0.134 | 0.130 | 0.127 | 0.143 | 0.154 |

**Simulated regression, R²**

| Dataset | Rows | Columns | Used to develop | Full mode | Compact mode | linear model | XGBoost | LightGBM | EBM | Kumo Tabular |
|---|---|---|---|---|---|---|---|---|---|---|
| 579_fri_c0_250_5 | 250 | 5 | no | 0.939 | 0.923 | 0.713 | 0.868 | 0.867 | 0.898 | 0.932 |
| 581_fri_c3_500_25 | 500 | 25 | no | 0.972 | 0.957 | 0.256 | 0.889 | 0.897 | 0.872 | 0.976 |
| 582_fri_c1_500_25 | 500 | 25 | no | 0.973 | 0.964 | 0.260 | 0.898 | 0.914 | 0.871 | 0.976 |
| 583_fri_c1_1000_50 | 1000 | 50 | no | 0.975 | 0.970 | 0.247 | 0.926 | 0.923 | 0.859 | 0.978 |
| 584_fri_c4_500_25 | 500 | 25 | no | 0.969 | 0.952 | 0.242 | 0.884 | 0.884 | 0.873 | 0.977 |
| 586_fri_c3_1000_25 | 1000 | 25 | no | 0.978 | 0.973 | 0.280 | 0.920 | 0.933 | 0.909 | 0.980 |
| 588_fri_c4_1000_100 | 1000 | 100 | no | 0.977 | 0.975 | 0.219 | 0.919 | 0.919 | 0.781 | 0.980 |
| 589_fri_c2_1000_25 | 1000 | 25 | no | 0.979 | 0.974 | 0.265 | 0.936 | 0.931 | 0.910 | 0.981 |
| 590_fri_c0_1000_50 | 1000 | 50 | no | 0.957 | 0.957 | 0.681 | 0.893 | 0.902 | 0.845 | 0.956 |
| 591_fri_c1_100_10 | 100 | 10 | no | 0.878 | 0.766 | 0.160 | 0.760 | 0.639 | 0.705 | 0.940 |
| 592_fri_c4_1000_25 | 1000 | 25 | no | 0.976 | 0.968 | 0.247 | 0.918 | 0.926 | 0.907 | 0.978 |
| 593_fri_c1_1000_10 | 1000 | 10 | no | 0.979 | 0.976 | 0.288 | 0.948 | 0.946 | 0.960 | 0.981 |
| 594_fri_c2_100_5 | 100 | 5 | no | 0.902 | 0.875 | 0.121 | 0.730 | 0.712 | 0.815 | 0.926 |
| 595_fri_c0_1000_10 | 1000 | 10 | no | 0.950 | 0.947 | 0.711 | 0.917 | 0.919 | 0.932 | 0.949 |
| 596_fri_c2_250_5 | 250 | 5 | no | 0.974 | 0.952 | 0.292 | 0.898 | 0.887 | 0.934 | 0.975 |
| 597_fri_c2_500_5 | 500 | 5 | no | 0.976 | 0.967 | 0.267 | 0.936 | 0.931 | 0.956 | 0.976 |
| 598_fri_c0_1000_25 | 1000 | 25 | no | 0.958 | 0.956 | 0.690 | 0.912 | 0.916 | 0.908 | 0.958 |
| 599_fri_c2_1000_5 | 1000 | 5 | no | 0.981 | 0.976 | 0.296 | 0.961 | 0.956 | 0.970 | 0.982 |
| 601_fri_c1_250_5 | 250 | 5 | no | 0.967 | 0.949 | 0.345 | 0.915 | 0.919 | 0.937 | 0.969 |
| 602_fri_c3_250_10 | 250 | 10 | no | 0.961 | 0.930 | 0.206 | 0.842 | 0.860 | 0.880 | 0.972 |
| 603_fri_c0_250_50 | 250 | 50 | no | 0.893 | 0.846 | 0.671 | 0.801 | 0.790 | 0.708 | 0.943 |
| 604_fri_c4_500_10 | 500 | 10 | no | 0.969 | 0.962 | 0.291 | 0.898 | 0.919 | 0.940 | 0.975 |
| 605_fri_c2_250_25 | 250 | 25 | no | 0.932 | 0.857 | 0.228 | 0.818 | 0.805 | 0.784 | 0.951 |
| 606_fri_c2_1000_10 | 1000 | 10 | no | 0.974 | 0.968 | 0.309 | 0.936 | 0.938 | 0.947 | 0.976 |
| 607_fri_c4_1000_50 | 1000 | 50 | no | 0.974 | 0.966 | 0.217 | 0.923 | 0.919 | 0.844 | 0.979 |
| 608_fri_c3_1000_10 | 1000 | 10 | no | 0.977 | 0.972 | 0.296 | 0.941 | 0.938 | 0.952 | 0.978 |
| 609_fri_c0_1000_5 | 1000 | 5 | no | 0.960 | 0.956 | 0.740 | 0.935 | 0.934 | 0.950 | 0.958 |
| 611_fri_c3_100_5 | 100 | 5 | no | 0.936 | 0.934 | 0.189 | 0.794 | 0.824 | 0.873 | 0.951 |
| 612_fri_c1_1000_5 | 1000 | 5 | no | 0.978 | 0.974 | 0.257 | 0.956 | 0.956 | 0.967 | 0.979 |
| 613_fri_c3_250_5 | 250 | 5 | no | 0.964 | 0.941 | 0.303 | 0.881 | 0.894 | 0.929 | 0.966 |
| 615_fri_c4_250_10 | 250 | 10 | no | 0.952 | 0.915 | 0.278 | 0.816 | 0.844 | 0.867 | 0.964 |
| 616_fri_c4_500_50 | 500 | 50 | no | 0.972 | 0.956 | 0.127 | 0.872 | 0.851 | 0.733 | 0.977 |
| 617_fri_c3_500_5 | 500 | 5 | no | 0.974 | 0.958 | 0.234 | 0.927 | 0.923 | 0.945 | 0.974 |
| 618_fri_c3_1000_50 | 1000 | 50 | no | 0.975 | 0.970 | 0.252 | 0.926 | 0.925 | 0.870 | 0.979 |
| 620_fri_c1_1000_25 | 1000 | 25 | no | 0.973 | 0.969 | 0.256 | 0.928 | 0.926 | 0.914 | 0.975 |
| 621_fri_c0_100_10 | 100 | 10 | no | 0.867 | 0.843 | 0.636 | 0.765 | 0.752 | 0.809 | 0.855 |
| 622_fri_c2_1000_50 | 1000 | 50 | no | 0.973 | 0.966 | 0.205 | 0.927 | 0.924 | 0.868 | 0.979 |
| 623_fri_c4_1000_10 | 1000 | 10 | no | 0.975 | 0.968 | 0.279 | 0.930 | 0.927 | 0.938 | 0.978 |
| 624_fri_c0_100_5 | 100 | 5 | no | 0.921 | 0.895 | 0.629 | 0.838 | 0.836 | 0.877 | 0.906 |
| 626_fri_c2_500_50 | 500 | 50 | no | 0.962 | 0.951 | 0.186 | 0.893 | 0.893 | 0.778 | 0.972 |
| 627_fri_c2_500_10 | 500 | 10 | no | 0.975 | 0.964 | 0.238 | 0.906 | 0.907 | 0.924 | 0.977 |
| 628_fri_c3_1000_5 | 1000 | 5 | no | 0.978 | 0.974 | 0.246 | 0.950 | 0.947 | 0.966 | 0.979 |
| 631_fri_c1_500_5 | 500 | 5 | no | 0.972 | 0.963 | 0.263 | 0.912 | 0.919 | 0.947 | 0.973 |
| 633_fri_c0_500_25 | 500 | 25 | no | 0.953 | 0.934 | 0.711 | 0.892 | 0.894 | 0.875 | 0.958 |
| 634_fri_c2_100_10 | 100 | 10 | no | 0.869 | 0.867 | 0.165 | 0.675 | 0.719 | 0.736 | 0.947 |
| 635_fri_c0_250_10 | 250 | 10 | no | 0.935 | 0.925 | 0.646 | 0.819 | 0.826 | 0.864 | 0.936 |
| 637_fri_c1_500_50 | 500 | 50 | no | 0.967 | 0.954 | 0.126 | 0.885 | 0.896 | 0.752 | 0.975 |
| 641_fri_c1_500_10 | 500 | 10 | no | 0.974 | 0.966 | 0.225 | 0.916 | 0.927 | 0.921 | 0.975 |
| 643_fri_c2_500_25 | 500 | 25 | no | 0.970 | 0.958 | 0.128 | 0.894 | 0.895 | 0.872 | 0.973 |
| 644_fri_c4_250_25 | 250 | 25 | no | 0.934 | 0.905 | 0.124 | 0.779 | 0.819 | 0.769 | 0.970 |
| 645_fri_c3_500_50 | 500 | 50 | no | 0.957 | 0.932 | 0.190 | 0.875 | 0.871 | 0.751 | 0.974 |
| 646_fri_c3_500_10 | 500 | 10 | no | 0.971 | 0.960 | 0.307 | 0.906 | 0.916 | 0.922 | 0.977 |
| 647_fri_c1_250_10 | 250 | 10 | no | 0.961 | 0.949 | 0.227 | 0.880 | 0.890 | 0.883 | 0.970 |
| 648_fri_c1_250_50 | 250 | 50 | no | 0.953 | 0.902 | 0.292 | 0.830 | 0.823 | 0.622 | 0.976 |
| 649_fri_c0_500_5 | 500 | 5 | no | 0.954 | 0.945 | 0.733 | 0.919 | 0.919 | 0.947 | 0.958 |
| 650_fri_c0_500_50 | 500 | 50 | no | 0.947 | 0.939 | 0.724 | 0.863 | 0.873 | 0.824 | 0.953 |
| 651_fri_c0_100_25 | 100 | 25 | no | 0.856 | 0.846 | 0.514 | 0.682 | 0.651 | 0.642 | 0.885 |
| 653_fri_c0_250_25 | 250 | 25 | no | 0.916 | 0.854 | 0.697 | 0.808 | 0.812 | 0.781 | 0.939 |
| 654_fri_c0_500_10 | 500 | 10 | no | 0.951 | 0.949 | 0.679 | 0.883 | 0.889 | 0.905 | 0.949 |
| 656_fri_c1_100_5 | 100 | 5 | no | 0.939 | 0.905 | 0.269 | 0.802 | 0.718 | 0.849 | 0.934 |
| 657_fri_c2_250_10 | 250 | 10 | no | 0.966 | 0.943 | 0.248 | 0.898 | 0.897 | 0.911 | 0.973 |
| 658_fri_c3_250_25 | 250 | 25 | no | 0.936 | 0.907 | 0.125 | 0.749 | 0.783 | 0.664 | 0.947 |
| strogatz_bacres1 | 400 | 2 | no | 1.000 | 1.000 | 0.989 | 0.988 | 0.997 | 1.000 | 1.000 |
| strogatz_bacres2 | 400 | 2 | no | 1.000 | 0.998 | 0.985 | 0.983 | 0.981 | 0.997 | 1.000 |
| strogatz_barmag1 | 400 | 2 | no | 1.000 | 0.998 | 0.837 | 0.927 | 0.990 | 0.987 | 1.000 |
| strogatz_barmag2 | 400 | 2 | no | 1.000 | 0.998 | 0.123 | 0.654 | 0.992 | 0.979 | 1.000 |
| strogatz_glider1 | 400 | 2 | no | 0.992 | 0.978 | 0.120 | 0.949 | 0.961 | 0.987 | 1.000 |
| strogatz_glider2 | 400 | 2 | no | 0.998 | 0.977 | 0.682 | 0.955 | 0.971 | 0.955 | 1.000 |
| strogatz_lv1 | 400 | 2 | no | 0.718 | 0.181 | -2.121 | 0.285 | 0.480 | 0.200 | 0.753 |
| strogatz_lv2 | 400 | 2 | no | 0.850 | 0.668 | 0.425 | 0.411 | 0.604 | 0.644 | 0.954 |
| strogatz_predprey1 | 400 | 2 | no | 0.988 | 0.961 | 0.384 | 0.766 | 0.714 | 0.827 | 0.998 |
| strogatz_predprey2 | 400 | 2 | no | 1.000 | 0.999 | 0.912 | 0.934 | 0.995 | 0.995 | 1.000 |
| strogatz_shearflow1 | 400 | 2 | no | 0.981 | 0.922 | 0.052 | 0.748 | 0.861 | 0.933 | 0.996 |
| strogatz_shearflow2 | 400 | 2 | no | 1.000 | 0.999 | 0.196 | 0.887 | 0.953 | 0.966 | 1.000 |
| strogatz_vdp1 | 400 | 2 | no | 1.000 | 0.998 | 0.043 | 0.854 | 0.958 | 0.983 | 1.000 |
| strogatz_vdp2 | 400 | 2 | no | 1.000 | 1.000 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 |

**Binary classification, macro F1**

| Dataset | Rows | Columns | Used to develop | Full mode | Compact mode | linear model | XGBoost | LightGBM | EBM | Kumo Tabular |
|---|---|---|---|---|---|---|---|---|---|---|
| agaricus_lepiota | 8145 | 85 | no | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| analcatdata_aids | 50 | 10 | yes | 0.788 | 0.788 | 0.325 | 0.601 | 0.674 | 0.601 | 1.000 |
| analcatdata_asbestos | 83 | 4 | yes | 0.711 | 0.731 | 0.745 | 0.705 | 0.825 | 0.796 | 0.777 |
| analcatdata_bankruptcy | 50 | 6 | yes | 0.881 | 0.840 | 0.881 | 0.769 | 0.843 | 0.845 | 0.837 |
| analcatdata_boxing1 | 120 | 11 | yes | 0.808 | 0.808 | 0.519 | 0.776 | 0.806 | 0.724 | 0.818 |
| analcatdata_boxing2 | 132 | 3 | yes | 0.700 | 0.700 | 0.688 | 0.765 | 0.739 | 0.783 | 0.801 |
| analcatdata_creditscore | 100 | 10 | yes | 1.000 | 1.000 | 0.867 | 0.976 | 1.000 | 0.976 | 1.000 |
| analcatdata_cyyoung8092 | 97 | 10 | yes | 0.721 | 0.721 | 0.750 | 0.666 | 0.701 | 0.684 | 0.748 |
| analcatdata_cyyoung9302 | 92 | 17 | yes | 0.722 | 0.722 | 0.721 | 0.722 | 0.681 | 0.697 | 0.835 |
| analcatdata_fraud | 42 | 18 | yes | 0.400 | 0.400 | 0.477 | 0.490 | 0.624 | 0.476 | 0.582 |
| analcatdata_japansolvent | 52 | 9 | yes | 0.757 | 0.757 | 0.883 | 0.883 | 0.769 | 0.845 | 0.922 |
| analcatdata_lawsuit | 264 | 4 | yes | 0.932 | 0.945 | 0.901 | 0.908 | 0.950 | 0.945 | 0.916 |
| appendicitis | 106 | 7 | yes | 0.694 | 0.731 | 0.776 | 0.753 | 0.743 | 0.692 | 0.753 |
| backache | 180 | 51 | yes | 0.461 | 0.461 | 0.464 | 0.561 | 0.578 | 0.464 | 0.461 |
| banana | 5300 | 2 | no | 0.902 | 0.896 | 0.441 | 0.726 | 0.897 | 0.896 | 0.904 |
| biomed | 209 | 13 | yes | 0.893 | 0.905 | 0.831 | 0.860 | 0.896 | 0.897 | 1.000 |
| breast_cancer | 286 | 25 | yes | 0.656 | 0.656 | 0.512 | 0.638 | 0.657 | 0.626 | 0.630 |
| breast_cancer_wisconsin_diagnostic | 569 | 30 | yes | 0.977 | 0.977 | 0.973 | 0.955 | 0.969 | 0.977 | 0.970 |
| breast_cancer_wisconsin_original | 683 | 80 | yes | 0.952 | 0.945 | 0.944 | 0.935 | 0.954 | 0.954 | 0.961 |
| bupa | 345 | 5 | yes | 0.607 | 0.607 | 0.618 | 0.560 | 0.571 | 0.651 | 0.615 |
| chess | 3196 | 37 | no | 0.994 | 0.978 | 0.970 | 0.991 | 0.992 | 0.993 | 0.994 |
| churn | 5000 | 29 | no | 0.912 | 0.866 | 0.605 | 0.877 | 0.884 | 0.891 | 0.935 |
| clean1 | 476 | 168 | yes | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - | 1.000 |
| clean2 | 6598 | 168 | no | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| coil2000 | 9822 | 527 | no | - | 0.485 | 0.485 | 0.539 | 0.527 | 0.512 | - |
| congressional_voting_records | 435 | 32 | yes | 0.956 | 0.956 | 0.966 | 0.962 | 0.961 | 0.956 | 0.966 |
| corral | 160 | 6 | yes | 1.000 | 1.000 | 0.871 | 1.000 | 1.000 | 1.000 | 1.000 |
| credit_approval_australia | 653 | 25 | yes | 0.880 | 0.874 | 0.864 | 0.873 | 0.888 | 0.877 | 0.874 |
| credit_approval_germany | 1000 | 54 | yes | 0.625 | 0.662 | 0.676 | 0.677 | 0.666 | 0.688 | 0.685 |
| dis | 3772 | 31 | no | 0.640 | 0.710 | 0.496 | 0.700 | 0.737 | 0.752 | 0.845 |
| GAMETES_Epistasis_2_Way_1000atts_0.4H_EDM_1_EDM_1_1 | 1600 | 1969 | yes | 0.457 | 0.441 | 0.495 | 0.495 | 0.503 | 0.493 | 0.478 |
| GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1 | 1600 | 40 | yes | 0.591 | 0.591 | 0.487 | 0.638 | 0.619 | 0.635 | 0.666 |
| GAMETES_Epistasis_2_Way_20atts_0.4H_EDM_1_1 | 1600 | 38 | yes | 0.786 | 0.786 | 0.463 | 0.745 | 0.743 | 0.749 | 0.793 |
| GAMETES_Epistasis_3_Way_20atts_0.2H_EDM_1_1 | 1600 | 40 | yes | 0.500 | 0.481 | 0.511 | 0.570 | 0.550 | 0.512 | 0.625 |
| GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM_2_001 | 1600 | 39 | yes | 0.704 | 0.704 | 0.487 | 0.655 | 0.665 | 0.679 | 0.718 |
| GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM_2_001 | 1600 | 39 | yes | 0.720 | 0.720 | 0.474 | 0.705 | 0.711 | 0.703 | 0.713 |
| glass2 | 163 | 9 | yes | 0.863 | 0.840 | 0.681 | 0.853 | 0.852 | 0.852 | 0.925 |
| haberman | 306 | 3 | yes | 0.444 | 0.444 | 0.479 | 0.550 | 0.499 | 0.524 | 0.555 |
| heart_disease_cleveland | 297 | 20 | yes | 0.843 | 0.829 | 0.815 | 0.772 | 0.816 | 0.836 | 0.830 |
| heart_disease_hungarian | 261 | 12 | yes | 0.758 | 0.755 | 0.741 | 0.770 | 0.769 | 0.744 | 0.770 |
| heart_disease_va_long_beach | 100 | 12 | yes | 0.499 | 0.499 | 0.438 | 0.534 | 0.591 | 0.534 | 0.553 |
| heart_disease_zurich | 105 | 13 | yes | 0.480 | 0.480 | 0.480 | 0.480 | 0.480 | 0.475 | 0.475 |
| hepatitis | 155 | 29 | yes | 0.678 | 0.678 | 0.667 | 0.694 | 0.707 | 0.738 | 0.751 |
| Hill_Valley_with_noise | 1212 | 100 | yes | 0.921 | 0.532 | 0.776 | 0.569 | 0.587 | 0.579 | 0.975 |
| Hill_Valley_without_noise | 1212 | 100 | yes | 0.967 | 0.566 | 0.833 | 0.636 | 0.609 | 0.571 | 0.998 |
| hypothyroid | 3163 | 26 | no | 0.875 | 0.863 | 0.669 | 0.865 | 0.898 | 0.879 | 0.911 |
| ionosphere | 351 | 33 | yes | 0.905 | 0.916 | 0.854 | 0.895 | 0.910 | 0.923 | 0.936 |
| irish | 500 | 6 | yes | 1.000 | 1.000 | 0.797 | 1.000 | 1.000 | 1.000 | 1.000 |
| kr_vs_kp | 3196 | 37 | no | 0.996 | 0.979 | 0.971 | 0.994 | 0.997 | 0.992 | 0.996 |
| labor | 57 | 57 | yes | 0.918 | 0.835 | 0.959 | 0.825 | 0.918 | 0.877 | 0.959 |
| lupus | 87 | 3 | yes | 0.764 | 0.764 | 0.788 | 0.703 | 0.692 | 0.747 | 0.786 |
| magic | 19020 | 10 | yes | 0.868 | 0.856 | 0.757 | 0.866 | 0.869 | 0.871 | 0.896 |
| mofn_3_7_10 | 1324 | 10 | yes | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| molecular_biology_promoters | 106 | 171 | yes | 0.851 | 0.851 | 0.884 | 0.943 | 0.905 | 0.884 | 0.867 |
| monk1 | 556 | 11 | yes | 1.000 | 1.000 | 0.729 | 1.000 | 1.000 | 1.000 | 1.000 |
| monk2 | 601 | 11 | yes | 1.000 | 0.509 | 0.397 | 0.812 | 0.808 | 0.608 | 1.000 |
| monk3 | 554 | 11 | yes | 0.989 | 0.989 | 0.982 | 0.989 | 0.989 | 0.989 | 0.989 |
| mushroom | 8124 | 85 | no | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| mux6 | 128 | 6 | yes | 1.000 | 1.000 | 0.546 | 1.000 | 0.969 | 0.937 | 1.000 |
| parity5 | 32 | 5 | yes | 0.225 | 0.225 | 0.273 | 0.333 | 0.333 | 0.156 | 0.111 |
| parity5+5 | 1124 | 10 | yes | 0.460 | 0.460 | 0.336 | 0.988 | 1.000 | 0.335 | 0.336 |
| phoneme | 5404 | 5 | yes | 0.848 | 0.826 | 0.674 | 0.881 | 0.888 | 0.853 | 0.911 |
| postoperative_patient_data | 88 | 16 | yes | 0.421 | 0.421 | 0.421 | 0.387 | 0.402 | 0.421 | 0.421 |
| prnn_crabs | 200 | 7 | yes | 1.000 | 0.980 | 1.000 | 0.900 | 0.970 | 0.930 | 1.000 |
| prnn_synth | 250 | 2 | yes | 0.880 | 0.880 | 0.864 | 0.856 | 0.848 | 0.848 | 0.896 |
| profb | 672 | 12 | yes | 0.464 | 0.436 | 0.489 | 0.561 | 0.575 | 0.529 | 0.636 |
| ring | 7400 | 20 | no | 0.972 | 0.971 | 0.759 | 0.968 | 0.974 | 0.975 | 0.981 |
| saheart | 462 | 9 | yes | 0.633 | 0.635 | 0.685 | 0.644 | 0.663 | 0.673 | 0.700 |
| sonar | 208 | 60 | yes | 0.846 | 0.807 | 0.758 | 0.855 | 0.893 | 0.913 | 0.901 |
| spambase | 4601 | 57 | yes | 0.954 | 0.945 | 0.918 | 0.950 | 0.958 | 0.955 | 0.965 |
| spect | 267 | 22 | yes | 0.714 | 0.714 | 0.694 | 0.707 | 0.678 | 0.714 | 0.645 |
| spectf | 349 | 44 | yes | 0.852 | 0.766 | 0.734 | 0.869 | 0.829 | 0.852 | 0.858 |
| threeOf9 | 512 | 9 | yes | 1.000 | 0.992 | 0.811 | 1.000 | 1.000 | 0.961 | 1.000 |
| tic_tac_toe | 958 | 18 | yes | 0.995 | 0.977 | 0.979 | 0.991 | 0.993 | 0.984 | 0.988 |
| titanic | 2099 | 26 | yes | 0.763 | 0.753 | 0.761 | 0.764 | 0.763 | 0.763 | 0.770 |
| tokyo1 | 959 | 42 | yes | 0.915 | 0.917 | 0.918 | 0.918 | 0.919 | 0.912 | 0.917 |
| twonorm | 7400 | 20 | no | 0.975 | 0.972 | 0.977 | 0.973 | 0.972 | 0.974 | 0.979 |
| xd6 | 973 | 9 | yes | 1.000 | 1.000 | 0.775 | 1.000 | 1.000 | 1.000 | 1.000 |

</details>

## Before you use these numbers

- **This is not an independent test.** Earlier versions of rampboost were scored on most of these datasets, and some of those scores guided the design. The column `used_to_develop` of [datasets.csv](datasets.csv) says `yes` when scores on a dataset, or on a copy of its rows, guided a choice before the algorithm was frozen. That is 116 datasets of 206. Expect optimistic scores on them.
- **The other 90 datasets do not make an independent test either.** Only 2 regression and 12 binary datasets are marked `no`, too few to draw a conclusion. The 76 datasets with the formulas of Friedman and Strogatz are all marked `no`, but earlier versions were scored on most of them.
- **Some datasets of the main tables are simulated too:** 4 of the 52 for regression and 24 of the 78 with two classes. The lines "not simulated" leave them out. On the others, full mode is no longer ahead of EBM in binary classification.
- **Many datasets are small.** Of the 130 datasets in the two main tables, 56 have fewer than 300 rows, so fewer than 75 test rows per fold. One result there says little.
- **Missing values are not tested.** They are removed for every model before the folds are made.
- **Categories are turned into 0/1 columns for every model.** Models that read categories directly, such as XGBoost, LightGBM and EBM, lose that advantage here.
- **Some test rows are not new.** In about a quarter of the datasets, some test rows have the same inputs as a training row. We kept them, for every model.
- **Tuning is light.** XGBoost and LightGBM get 50 trials on one split. A longer search could raise their scores. Another search can also move the score of one dataset by more than 0.005, in either direction.
- **Some datasets are near copies of others**, for example `197_cpu_act` and `573_cpu_act`, or `chess` and `kr_vs_kp`. We kept the published list as it is, so a count of datasets is not a count of independent results, and the sign test is a little too sure.
- **Times in `scores.csv` are rough.** Several fits ran at once on the same machine. `timing.csv` has the times measured one fit at a time.

## Protocol

### Datasets

- [PMLB](https://github.com/EpistasisLab/pmlb) is a public collection of tables. We use the 216 datasets chosen by [Billa et al.](https://arxiv.org/abs/2601.00428), without the 10 that have more than 25,000 rows after preparation. That leaves 206: 128 for regression and 78 for binary classification.
- The size limit was set before the scores, because of the training time of rampboost. It applies to every model.
- 76 of the regression datasets are simulated with the formulas of Friedman (`*_fri_c*`) and Strogatz (`strogatz_*`). They are the kind of smooth target rampboost is built for, so they have a table of their own.
- 28 other datasets are simulated: their rows come from a formula, a random generator or a simulation program, not from observations. They stay in the main tables, and `synthetic` marks them in `datasets.csv`, with the 76 above. We marked them by hand after the scores, from their names and public descriptions. Some cases are open to debate: lists of game positions (`chess`, `kr_vs_kp`, `tic_tac_toe`) and mushrooms described from a field guide (`mushroom`, `agaricus_lepiota`) are marked `no`.
- `download.py` takes the tables from one fixed commit of PMLB and checks the sha256 sum of each file.

### Preparation and folds

`folds.py` follows the preparation of Billa et al. Details that the paper does not give, such as the limit of 10 values and the seed, come from [their code](https://github.com/mattiabilla/CA-IML) and the PMLB package that it calls:

1. Remove the columns with more than 30% of missing values, then the rows that still have a missing value.
2. Turn each column of whole numbers with at most 10 different values into 0/1 columns, one per value, without the first value.
3. Split the rows into 4 parts at random (seed 2025). In classification, each part has the same share of each class. Each part is the test set once, and the other three are the training set. These four splits are called folds.
4. Subtract the median of each other column and divide by its interquartile range (the distance between the first and the third quarter of the values). In regression, do the same to the target. Both numbers come from the training rows. A column whose interquartile range is 0 is only centered. This happens in 9 datasets, and to the target of `solar_flare`.

### Models

| Name in `scores.csv` | Model and settings |
|---|---|
| `rampboost` | full mode, default settings |
| `rampboost-compact` | `compact=True`, other settings at their defaults |
| `linear` | ridge regression or logistic regression on standardized columns, penalty chosen by cross-validation on the training rows |
| `xgboost`, `lightgbm` | 50 trials of Optuna on one 67/33 split of the training rows, then one fit on all of them |
| `ebm` | EBM, the additive model of [interpret](https://github.com/interpretml/interpret), default settings, interactions included |
| `kumo` | [Kumo Tabular](https://github.com/NVIDIA/structured-data-models), a model pretrained on artificial tables, size `small`, 8 estimators, no tuning |

- `models.py` has the exact settings, with the reason for each choice. No setting is chosen by hand for one dataset.
- The search of XGBoost and LightGBM covers 25 to 800 trees, a learning rate of 0.01 to 0.3, 60% to 100% of the rows and 50% to 100% of the columns per tree, and an L2 penalty of 0, 1 or 10. XGBoost also has a depth of 2 to 8 and a minimum child weight of 1 to 5, LightGBM 2 to 32 leaves and 2 to 20 rows per leaf. We chose these ranges, before any score of this version. They do not come from a paper.
- `small` is the smallest of the three sizes of Kumo Tabular. We use it to keep the CPU time low. The package default is `large`, which is more accurate according to [its authors](https://arxiv.org/abs/2611.23001).

### Limits

- One fit is one process with one thread. It may use one hour of CPU time and 8 GB of memory, tuning and predictions included.
- Kumo Tabular may use 16 GB. It reads all the rows at once and needs more memory than the others on wide tables. A dataset that it cannot finish leaves its comparison, so we gave it more room.
- A fit over a limit is stopped and counts as a failure. The same goes for a fit that has not finished 4 hours after its start: a process that is stuck uses no CPU time.
- The same work takes more CPU time when other fits share the processor. So a fit stopped for its time while others ran gets a second run, alone, after all the others. Only this second run counts. The rule is the same for every model. In the pilot, the only fit over the time limit was the full mode of rampboost on `coil2000`.
- When the machine itself runs short of memory, the latest fit is stopped and run again later, alone. That is not a failure of the model.

### Scores

- Regression: R², the share of the variance of the target that the model explains. 1 is perfect, 0 is as good as the mean, and it can be negative.
- Classification: macro F1, the F1 score of each class, averaged over the two classes. Every model predicts the class with a probability above 0.5.
- The score of a model on a dataset is the median of its 4 folds.
- `scores.csv` also has the root mean squared error (`rmse`, on the target after step 4 above) and the area under the ROC curve (`auc`).

### Counting

- Two models tie on a dataset when their scores differ by less than 0.005. This number was set in advance.
- A dataset where one fold of rampboost failed counts as a loss against every model that finished its 4 folds.
- A dataset where only the other model failed leaves the count of that pair. So does a dataset where both failed.
- Median differences use the datasets that both models finished.
- Every failure stays in `scores.csv`, with its reason.
- We publish three groups, all of them: regression, simulated regression, and binary classification. The first and the third are also counted on their datasets marked `no` in `used_to_develop`, and on those marked `no` in `synthetic`. In the second, all datasets have the same marks.
- The counts without the simulated datasets and the sign test were added after the scores.

## Run it again

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/), and about 24 GB of memory for Kumo Tabular. Our run took 111 hours of CPU time, not counting the first attempts of fits that ran twice.

```bash
git clone https://github.com/LeoLaborie/rampboost
cd rampboost
uv venv -p 3.11 ../bench-env
uv pip install -p ../bench-env -r benchmarks/requirements.txt .
uv venv -p 3.11 ../kumo-env
uv pip install -p ../kumo-env -r benchmarks/requirements-kumo.txt

../bench-env/bin/python benchmarks/tables.py  # the tables of this page, from our results

rm benchmarks/results/*  # our results: the scripts keep the lines they find there
../bench-env/bin/python benchmarks/download.py
../bench-env/bin/python benchmarks/run.py --jobs 8 --python-kumo ../kumo-env/bin/python
../bench-env/bin/python benchmarks/timing.py
../bench-env/bin/python benchmarks/max_rules.py
../bench-env/bin/python benchmarks/tables.py
```

- `run.py` runs only the fits that have no line in `results/scores.csv`. You can stop it with Ctrl-C and start the same command again. To repeat one fit, delete its line.
- The scripts refuse to mix versions in the result files. The version of rampboost ends with a checksum of its code, for example `0.1.0+1a2b3c4d`, because the code can change under the same number. Our results say `0.1.0.dev0+bfa6f755`: the code of version 0.1.0, before its release.
- Kumo Tabular downloads its weights from Hugging Face the first time. Without `--python-kumo`, its lines say `not run`.
- It starts the longest fits first, keeps 3 GB of memory free, and prints one line per minute: fits done, fits left, time left.
- `--models` and `--datasets` run a part of the benchmark. `--pilot` runs one fold of ten datasets and writes to `runs/pilot/`, not to `results/`.
- Run `timing.py` on a machine that does nothing else.

One fit alone, for example fold 0 of `1027_ESL`:

```bash
OMP_NUM_THREADS=1 ../bench-env/bin/python benchmarks/models.py 1027_ESL 0 xgboost
```

## Files

| File | Content |
|---|---|
| `datasets.csv` | the datasets: rows and columns after preparation, sha256 sum, `synthetic` (yes for all simulated datasets, in every table), `used_to_develop` |
| `download.py`, `folds.py` | the data, its preparation and the folds |
| `models.py` | every model and its settings |
| `run.py` | runs the fits and writes `results/scores.csv` |
| `timing.py` | training time and memory by size of the data, `results/timing.csv` |
| `max_rules.py` | score of the compact mode by `max_rules`, `results/max_rules.csv` |
| `tables.py` | makes every table from `results/` |
| `requirements.txt`, `requirements-kumo.txt` | exact versions of the two environments |
| `results/environment.json` | machine, and versions of every package in the two environments |
