# rampboost

Boosted fuzzy IF-THEN rules for tabular data: regression and binary classification, on CPU, with a scikit-learn API.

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
model.fit(X_train, y_train)  # about {{QUICKSTART_SECONDS}} s for 426 rows, one CPU core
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

That is the whole model. It classifies 97% of the 143 test rows correctly. `worst area`, a column of the dataset, is the mean area of the three largest cell nuclei in an image.

Over ten random splits, models with `max_rules=6` average 96.0%, compact models without `max_rules` (25 to 29 rules) 96.9%, and a logistic regression 97.4%. The example shows the output, not an advantage. It is not medical advice.

## Reading a rule

`worst area is high(517..1087)` is 0 below 517, 1 above 1087, and rises in a straight line in between. `low` is the reverse. A tumor with a worst area of 844 is "high" at 0.575, so R1 adds 0.575 x 4.33 = 2.49 points. The values of several conditions are multiplied. Negative points speak for the other class, "benign".

The ends of a ramp are often well inside the range of the data: the largest `worst area` is 4254, and R1 counts it like 1087.

![Points added by rule R1: 0 up to a worst area of 517, then a straight line up to +4.33 at 1087. A hard cut-off would jump from 0 to +4.33 at 802.](https://raw.githubusercontent.com/LeoLaborie/rampboost/main/docs/figures/ramp.svg)

`explain_text` does this arithmetic for one row:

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

Both accept missing values, and choose the number of rules, up to `max_rules`, by cross-validation inside `fit`.

## When to use it

- You have a numeric table with roughly 100 to 10,000 rows.
- Someone has to read the model and agree with it, at some cost in accuracy (compact mode).
- You expect smooth effects, as in mixtures, materials or process settings.
- You want a reasonable score without tuning, and you can wait (full mode: up to {{FULL_MAX_MINUTES}} minutes below 10,000 rows in our benchmark).

Try a linear model first. If it scores the same, keep it.

## When to use something else

- **Accuracy is all that matters:** first try a model pretrained on other tables, [TabPFN](https://github.com/PriorLabs/TabPFN) or [Kumo Tabular](https://github.com/NVIDIA/structured-data-models). Kumo Tabular was more accurate on {{REG_KUMO_LOSSES}} of {{REG_N}} regression datasets.
- **You need fast training:** use LightGBM or XGBoost.
- **You prefer one curve per feature:** use [EBM](https://github.com/interpretml/interpret), also more accurate than our compact mode in our tests.
- **You want hard cut-offs, or rules within seconds:** try [fastogb](https://github.com/fyan102/fastogb), or FIGS in [imodels](https://github.com/csinva/imodels) (version 3.0.4 needs scikit-learn below 1.10).
- **You have mostly categories, or more than two classes:** there are [recipes](https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md#text-and-category-columns), but other tools handle both directly.
- **The largest values matter most, or lie outside the training data:** ramps are flat there, and a compact model can predict far too low. In full mode, predictions far outside can also move part of the way back to the mean of the target.

## Benchmarks

We ran the 216 public [PMLB](https://github.com/EpistasisLab/pmlb) datasets chosen by [Billa et al.](https://arxiv.org/abs/2601.00428), minus 10 with more than 25,000 rows. Each cell counts the datasets where rampboost was better / tied / worse. A tie is a difference under 0.005, in R² for regression and in macro F1 (the average F1 score of the two classes) for classification.

| | vs linear model | vs XGBoost | vs LightGBM | vs EBM | vs Kumo Tabular |
|---|---|---|---|---|---|
| Regression, {{REG_N}} datasets, full mode | {{REG_LIN}} | {{REG_XGB}} | {{REG_LGBM}} | {{REG_EBM}} | {{REG_KUMO}} |
| Same datasets, compact mode | {{REGC_LIN}} | {{REGC_XGB}} | {{REGC_LGBM}} | {{REGC_EBM}} | {{REGC_KUMO}} |
| Binary classification, {{BIN_N}} datasets, full mode | {{BIN_LIN}} | {{BIN_XGB}} | {{BIN_LGBM}} | {{BIN_EBM}} | {{BIN_KUMO}} |
| Same datasets, compact mode | {{BINC_LIN}} | {{BINC_XGB}} | {{BINC_LGBM}} | {{BINC_EBM}} | {{BINC_KUMO}} |

In full mode, the median of rampboost minus XGBoost is {{REG_XGB_MEDIAN_GAP}} in R² and {{BIN_XGB_MEDIAN_GAP}} in macro F1. For compact minus full, it is {{COMPACT_REG_MEDIAN}} and {{COMPACT_BIN_MEDIAN}}.

- This is not an independent test. On 116 of the 206 datasets, earlier scores guided a choice, so expect optimistic results there.
- The table leaves out {{SYN_N}} simulated regression datasets, the kind of smooth target rampboost is built for.
- XGBoost and LightGBM had light tuning, 50 trials. EBM and Kumo Tabular had none.
- Missing values were removed for every model, so they are not tested.
- rampboost did not finish {{N_UNFINISHED}} datasets in full mode and {{N_UNFINISHED_COMPACT}} in compact mode, within one hour of CPU time and 8 GB per fit. They count as losses.

[The benchmark page](https://github.com/LeoLaborie/rampboost/blob/main/benchmarks/README.md) has every dataset, the counts without those 116, and the commands to run it again.

## Speed

Training is much slower than gradient boosting. Seconds for one fit, on one core of an {{CPU_NAME}}:

| Data | Rows x columns | Compact | Full | XGBoost | EBM |
|---|---|---|---|---|---|
| Simulated regression | 1,000 x 10 | {{T1_COMPACT}} | {{T1_FULL}} | {{T1_XGB}} | {{T1_EBM}} |
| Spam emails, binary | 3,450 x 57 | {{T2_COMPACT}} | {{T2_FULL}} | {{T2_XGB}} | {{T2_EBM}} |
| Simulated regression | 8,000 x 10 | {{T3_COMPACT}} | {{T3_FULL}} | {{T3_XGB}} | {{T3_EBM}} |
| Simulated regression | 8,000 x 50 | {{T4_COMPACT}} | {{T4_FULL}} | {{T4_XGB}} | {{T4_EBM}} |
| Simulated binary | 50,000 x 20 | {{T5_COMPACT}} | {{T5_FULL}} | {{T5_XGB}} | {{T5_EBM}} |

XGBoost and EBM ran with default settings, without tuning. In full-mode regression, {{MEM_ROWS}} rows took {{MEM_GB}} GB of memory.

## Known limits

- Most rules change on another sample of the same data. Over the ten splits above, the models with `max_rules=6` used 11 different columns, and only one column appeared in all ten. The rules describe this model, not the world.
- When two rules use the same or related features, one of them can point the wrong way. Add up their points first.
- No sample weights, monotonic constraints, prediction intervals or recalibrated probabilities.

## Status

This is version 0.1.0, a first release, maintained by one person. [Bug reports](https://github.com/LeoLaborie/rampboost/blob/main/CONTRIBUTING.md) are welcome. Until 1.0, a new version can give different models. The [changelog](https://github.com/LeoLaborie/rampboost/blob/main/CHANGELOG.md) says when it does.

## Learn more

- [Guide](https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md): recipes, parameters, the JSON format
- [How it works, with references](https://github.com/LeoLaborie/rampboost/blob/main/docs/how-it-works.md)

The closest published method we know is [orthogonal gradient boosting](https://arxiv.org/abs/2402.15691) (Yang et al., 2024), which learns rules with hard cut-offs. rampboost builds on published work on fuzzy rules and boosting, listed in [How it works](https://github.com/LeoLaborie/rampboost/blob/main/docs/how-it-works.md#references). It is an independent project, not affiliated with any commercial product.

License: [Apache-2.0](https://github.com/LeoLaborie/rampboost/blob/main/LICENSE).
