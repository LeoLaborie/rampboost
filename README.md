# rampboost

[![PyPI](https://img.shields.io/pypi/v/rampboost)](https://pypi.org/project/rampboost/) [![CI](https://github.com/LeoLaborie/rampboost/actions/workflows/ci.yml/badge.svg)](https://github.com/LeoLaborie/rampboost/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/LeoLaborie/rampboost/blob/main/LICENSE)

Boosted fuzzy IF-THEN rules for tabular data: regression and binary classification, on CPU, with a scikit-learn API. A fuzzy rule can apply in part: its conditions go gradually from 0 to 1 instead of switching at a cut-off.

```
pip install rampboost pandas
```

pandas is optional. It puts column names in the rules.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from rampboost import RampBoostClassifier

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target_names[data.target]  # "benign" or "malignant"
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = RampBoostClassifier(compact=True, max_rules=6)
model.fit(X_train, y_train)  # about 1.1 s for 426 rows, one CPU core
print(model.rules_text())
```

```
score = 0.436 + the points of each rule. Above 0: class 'malignant'.
R1  +4.33  IF worst area is high(517..1087)
R2  -3.42  IF worst concave points is low(0.0989..0.1614)
R3  -3.15  IF mean texture is low(16.17..21.6)
R4  +2.94  IF area error is high(17.9..44.9)
R5  -2.11  IF worst symmetry is low(0.248..0.406)
R6  +1.68  IF worst smoothness is high(0.1323..0.1458)
```

That is the whole model. It classifies 97% of the 143 test rows correctly. `predict`, `predict_proba` and `score` work as in scikit-learn. The column `worst area` is the mean area of the three largest cell nuclei in an image.

Over ten random splits, models with `max_rules=6` average 96.0%, compact models without `max_rules` (25 to 29 rules) 96.9%, and a logistic regression 97.4%. This is not medical advice.

## Reading a rule

`worst area is high(517..1087)` is 0 below 517, 1 above 1087, and rises in a straight line in between. `low` is the reverse. A tumor with a worst area of 844 is "high" at 0.575, so R1 adds 0.575 x 4.33 = 2.49 points. The values of several conditions are multiplied. Negative points speak for the other class, "benign".

![Points added by rule R1: 0 up to a worst area of 517, then a straight line up to +4.33 at 1087. A hard cut-off would jump from 0 to +4.33 at 802.](https://raw.githubusercontent.com/LeoLaborie/rampboost/main/docs/figures/ramp.svg)

`explain_text` does this arithmetic for one row, with the largest effect first:

```python
print(model.explain_text(X_test.iloc[[0]]))
```

```
score +5.07, probability of class 'malignant' 0.99, predicted class 'malignant'
start  +0.436
R1      +2.49  = 0.575 x +4.33   worst area = 844.4, high(517..1087)
R4      +1.72  = 0.586 x +2.94   area error = 33.67, high(17.9..44.9)
R6      +1.68  = 1.000 x +1.68   worst smoothness = 0.1574, high(0.1323..0.1458)
R5     -0.634  = 0.301 x -2.11   worst symmetry = 0.3585, low(0.248..0.406)
R3     -0.621  = 0.197 x -3.15   mean texture = 20.52, low(16.17..21.6)
no effect: R2
```

The probability is `1 / (1 + exp(-score))`. Printed numbers are rounded. `export_rules()` returns the exact ones, and [a short script](https://github.com/LeoLaborie/rampboost/blob/main/examples/score_from_json.py) computes scores from them without rampboost.

## Two modes

- **Compact** (`compact=True`): at most 30 rules, at most 3 conditions each, and a fixed number of points per rule. You can print it and check it by hand.
- **Full** (the default): tuned for accuracy, slower, and not made for reading. It has up to 200 rules in regression and 100 in classification, with [linear formulas and other additions](https://github.com/LeoLaborie/rampboost/blob/main/docs/how-it-works.md#what-full-mode-adds).

Both accept missing values, and choose the number of rules, up to `max_rules`, by cross-validation inside `fit`. Start with compact mode, which trains several times faster. Then check whether full mode scores better on your data.

## When to use it

- You have a numeric table with roughly 100 to 10,000 rows.
- Someone has to read the model and agree with it, at some cost in accuracy (compact mode).
- You expect smooth effects, as in mixtures, materials or process settings.
- You want a reasonable score without tuning, and you can wait. On the datasets below with 1,000 to 10,000 rows, full-mode fits took 2 minutes of CPU time in the median, one in ten took over 16, and the slowest reached our limit of 60.

Try a linear model first. If it scores the same, keep it.

## When to use something else

- **Accuracy is all that matters:** first try a model pretrained on artificial tables, [Kumo Tabular](https://github.com/NVIDIA/structured-data-models) or [TabPFN](https://github.com/PriorLabs/TabPFN) (its recent weights have non-commercial licenses). Kumo Tabular was more accurate than our full mode on 30 of 52 regression and 43 of 77 binary datasets.
- **You need fast training:** use LightGBM or XGBoost.
- **You prefer one curve per feature:** use [EBM](https://github.com/interpretml/interpret). In the table below, our compact mode is behind it more often than ahead.
- **You want hard cut-offs, or rules within seconds:** try [fastogb](https://github.com/fyan102/fastogb), or FIGS in [imodels](https://github.com/csinva/imodels) (version 3.0.4 needs scikit-learn below 1.10, and `pip install six`).
- **You have mostly categories, or more than two classes:** there are [recipes](https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md#text-and-category-columns), but other tools handle both directly.
- **The largest values matter most, or lie outside the training data:** ramps are flat there, so a compact model can predict far too low. Far outside, full mode can also drift back toward the mean of the target.

## Benchmarks

Full mode scores close to XGBoost, LightGBM and EBM, and behind Kumo Tabular. Compact mode scores a little lower. One fit takes much longer than one fit of XGBoost, in both modes. This is not an independent test: we used earlier scores on 50 of the 52 regression datasets and 66 of the 78 binary ones to design rampboost, so expect optimistic results.

We ran the 216 public [PMLB](https://github.com/EpistasisLab/pmlb) datasets chosen by [Billa et al.](https://arxiv.org/abs/2601.00428), minus 10 with more than 25,000 rows. Each cell counts the datasets where rampboost was better / tied / worse. A tie is a difference under 0.005, in R² for regression and in macro F1 (the average F1 score of the two classes) for classification.

| | vs linear model | vs XGBoost | vs LightGBM | vs EBM | vs Kumo Tabular |
|---|---|---|---|---|---|
| Regression, 52 datasets, full mode | 36 / 6 / 10 | 24 / 16 / 12 | 26 / 13 / 13 | 23 / 14 / 15 | 4 / 18 / 30 |
| Same datasets, compact mode | 34 / 4 / 14 | 23 / 7 / 22 | 22 / 9 / 21 | 15 / 11 / 26 | 3 / 6 / 43 |
| Median difference in R², full mode | +0.045 | +0.004 | +0.006 | +0.001 | -0.009 |
| Binary classification, 78 datasets, full mode | 45 / 15 / 18 | 31 / 23 / 24 | 22 / 29 / 27 | 27 / 29 / 21 | 12 / 22 / 43 |
| Same datasets, compact mode | 41 / 15 / 22 | 25 / 19 / 34 | 17 / 21 / 40 | 19 / 21 / 37 | 8 / 18 / 51 |
| Median difference in macro F1, full mode | +0.016 | +0.000 | +0.000 | +0.000 | -0.009 |

A median difference is rampboost minus the other model. Against XGBoost, LightGBM and EBM, chance alone could explain the full-mode counts (sign test, p > 0.05): they are not a ranking.

From full to compact mode, the median change is -0.008 in R² and +0.000 in macro F1. One dataset in ten loses at least 0.045 in R², or 0.032 in macro F1.

- The table leaves out 76 simulated regression datasets with smooth targets, which would make rampboost look better. It keeps 28 other simulated datasets, 24 of them binary.
- XGBoost and LightGBM had light tuning, 50 trials. The others ran with default settings, Kumo Tabular in its smallest size. But rampboost compares settings inside `fit`: full mode used about 9 times the CPU time of XGBoost, tuning included.
- For every model, missing values were removed and categories became 0/1 columns, so this does not test how each model handles them.
- Each fit had one hour of CPU time and 8 GB of memory (16 GB for Kumo Tabular). Full mode did not finish 1 dataset, which counts as a loss. EBM and Kumo Tabular each missed 1 binary dataset, which their column leaves out.

[The benchmark page](https://github.com/LeoLaborie/rampboost/blob/main/benchmarks/README.md) has every dataset, the counts without the simulated ones or without those used to design rampboost, and the commands to run it again.

## Speed

Seconds for one fit, on one core of an Intel(R) Core(TM) Ultra 7 155H:

| Data | Rows x columns | Compact | Full | XGBoost | EBM |
|---|---|---|---|---|---|
| Simulated regression | 1,000 x 10 | 5.7 | 49 | 0.1 | 45 |
| Spam emails, binary | 3,450 x 57 | 22 | 556 | 0.1 | 153 |
| Simulated regression | 8,000 x 10 | 23 | 82 | 0.1 | 52 |
| Simulated regression | 8,000 x 50 | 72 | 544 | 0.7 | 244 |
| Simulated binary | 50,000 x 20 | 79 | 1,273 | 0.6 | 197 |

XGBoost and EBM ran with default settings. The tuned XGBoost of the scores above fits 51 models. In regression, one full-mode fit on 50,000 x 20 took 3.33 GB of memory.

## Known limits

- Most rules change on another sample of the same data. Over the ten splits above, the models with `max_rules=6` used 11 different columns, and only one column appeared in all ten.
- When two rules use the same or related features, one of them can point the wrong way. Add up their points first.
- No sample weights, monotonic constraints, prediction intervals or recalibrated probabilities.

## Status

This is version 0.1.0, a first release, maintained by one person. [Bug reports](https://github.com/LeoLaborie/rampboost/blob/main/CONTRIBUTING.md) are welcome. Until 1.0, a new version can give different models. The [changelog](https://github.com/LeoLaborie/rampboost/blob/main/CHANGELOG.md) says when it does.

## Learn more

- [Guide](https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md): recipes, parameters, the JSON format
- [How it works, with references](https://github.com/LeoLaborie/rampboost/blob/main/docs/how-it-works.md)

The closest published method we know is [orthogonal gradient boosting](https://arxiv.org/abs/2402.15691) (Yang et al., 2024), which learns rules with hard cut-offs. rampboost builds on published work on fuzzy rules and boosting, listed in [How it works](https://github.com/LeoLaborie/rampboost/blob/main/docs/how-it-works.md#references). It is an independent project, not affiliated with any commercial product.

License: [Apache-2.0](https://github.com/LeoLaborie/rampboost/blob/main/LICENSE).
