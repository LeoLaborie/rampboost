# rampboost

Boosted fuzzy IF-THEN rules for tabular data: regression and binary classification, on CPU, with a scikit-learn API.

```
pip install rampboost pandas
```

rampboost itself does not need pandas. The examples use it to show column names in the rules.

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

That is the whole model. It classifies 97% of the 143 test rows correctly. Without `max_rules`, it keeps 28 rules and classifies 99% correctly.

Over ten random splits, models with `max_rules=6` average 96.0% and a logistic regression averages 97.4%. The example shows the output, not an advantage, and it is not medical advice.

## Reading a rule

`worst area is high(517..1087)` is 0 below 517, 1 above 1087, and rises in a straight line in between. `low` is the reverse. A tumor with a worst area of 844 is "high" at 0.575, so R1 adds 0.575 x 4.33 = 2.49 points. When a rule has several conditions, their values are multiplied.

Negative points push the score toward the other class. R2 says that a low value of `worst concave points` speaks for "benign".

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

The printed numbers are rounded. `export_rules()` returns the exact ones, ready for JSON, and [a short script](https://github.com/LeoLaborie/rampboost/blob/main/examples/score_from_json.py) recomputes the scores from them without rampboost.

## Two modes

- **Compact** (`compact=True`): at most 30 rules, at most 3 conditions each, and every rule adds a fixed number of points. You can print it and check it by hand. Lower `max_rules` for a shorter list.
- **Full** (the default): tuned for accuracy. It can grow to 200 rules in regression and 100 in classification, and end rules with linear formulas. In regression it can also add a model of the logarithm of the target, and prototype rules ("IF the row is near this training row", from a Gaussian process). Do not expect to read it.

On the benchmark below, going from full to compact changed R² by {{COMPACT_REG_MEDIAN}} in the median (80% of the datasets: from {{COMPACT_REG_P10}} to {{COMPACT_REG_P90}}) and macro F1 by {{COMPACT_BIN_MEDIAN}} (from {{COMPACT_BIN_P10}} to {{COMPACT_BIN_P90}}).

Both modes choose the number of rules by cross-validation inside `fit`. There are no penalties to tune, and `max_rules` is your choice of length. Both accept missing values.

## When to use it

- You have a numeric table with roughly 100 to 10,000 rows.
- Someone has to read the model and agree with it, and you can give up some accuracy for that (compact mode).
- You expect smooth effects, as in mixtures, materials or process settings.
- You want a reasonable score without tuning, and you can wait (full mode: from seconds to about {{FULL_MAX_MINUTES}} minutes below 10,000 rows).

Try a linear model first. If it scores the same, keep it.

## When to use something else

- **Accuracy is all that matters:** try a pretrained model for tables such as TabPFN or Kumo Tabular first. Kumo Tabular was more accurate than rampboost on {{REG_KUMO_LOSSES}} of {{REG_N}} regression datasets.
- **You need fast training:** use LightGBM or XGBoost.
- **You prefer one curve per feature to a list of rules:** use [EBM](https://github.com/interpretml/interpret). In our tests it was also more accurate than our compact mode.
- **You want hard cut-offs, or rules in under a second:** look at FIGS in [imodels](https://github.com/csinva/imodels), or at [fastogb](https://github.com/fyan102/fastogb).
- **Your columns are mostly categories, or you have more than two classes:** there are [recipes](https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md#text-and-category-columns), but other tools handle both directly.
- **You need predictions outside the range of the training data:** ramps are flat there.

## Benchmarks

[PMLB](https://github.com/EpistasisLab/pmlb) is a public collection of tabular datasets. Each cell counts the datasets where rampboost was better / tied / worse. A tie is a difference under 0.005, in R² for regression and in macro F1 (the F1 score averaged over the two classes) for classification.

| | vs linear model | vs XGBoost | vs LightGBM | vs EBM | vs Kumo Tabular |
|---|---|---|---|---|---|
| Regression, {{REG_N}} datasets, full mode | {{REG_LIN}} | {{REG_XGB}} | {{REG_LGBM}} | {{REG_EBM}} | {{REG_KUMO}} |
| Same datasets, compact mode | {{REGC_LIN}} | {{REGC_XGB}} | {{REGC_LGBM}} | {{REGC_EBM}} | {{REGC_KUMO}} |
| Binary classification, {{BIN_N}} datasets, full mode | {{BIN_LIN}} | {{BIN_XGB}} | {{BIN_LGBM}} | {{BIN_EBM}} | {{BIN_KUMO}} |
| Same datasets, compact mode | {{BINC_LIN}} | {{BINC_XGB}} | {{BINC_LGBM}} | {{BINC_EBM}} | {{BINC_KUMO}} |

In full mode, the median difference with XGBoost is {{REG_XGB_MEDIAN_GAP}} in R² and {{BIN_XGB_MEDIAN_GAP}} in macro F1.

How to read these numbers:

- PMLB is not an independent test. We looked at these datasets during development, and scores on the marked ones are optimistic.
- The regression rows leave out {{SYN_N}} synthetic datasets (Friedman and Strogatz formulas). They are the kind of smooth target rampboost is built for, and they have their own table.
- XGBoost and LightGBM were tuned with 50 trials on one split, which is light tuning. EBM and Kumo Tabular (the `small` size) ran with their default settings.
- For every model, we removed the rows with missing values and turned categories into 0/1 columns. This benchmark does not test missing values.
- We ran the datasets with at most 25,000 rows, with a limit of one hour of CPU time and 8 GB of memory per fit (16 GB for Kumo Tabular). rampboost did not finish {{N_UNFINISHED}} datasets in full mode and {{N_UNFINISHED_COMPACT}} in compact mode. They count as losses.

[The benchmark page](https://github.com/LeoLaborie/rampboost/blob/main/benchmarks/README.md) has every dataset, the losses included, and the commands to run it again.

## Speed

Training is much slower than gradient boosting. Seconds for one fit, on one core of an {{CPU_NAME}}:

| Data | Rows x columns | Compact | Full | XGBoost | EBM |
|---|---|---|---|---|---|
| Simulated regression | 1,000 x 10 | {{T1_COMPACT}} | {{T1_FULL}} | {{T1_XGB}} | {{T1_EBM}} |
| Spam emails, binary | 3,450 x 57 | {{T2_COMPACT}} | {{T2_FULL}} | {{T2_XGB}} | {{T2_EBM}} |
| Simulated regression | 8,000 x 10 | {{T3_COMPACT}} | {{T3_FULL}} | {{T3_XGB}} | {{T3_EBM}} |
| Simulated regression | 8,000 x 50 | {{T4_COMPACT}} | {{T4_FULL}} | {{T4_XGB}} | {{T4_EBM}} |
| Simulated binary | 50,000 x 20 | {{T5_COMPACT}} | {{T5_FULL}} | {{T5_XGB}} | {{T5_EBM}} |

XGBoost and EBM are one fit with their default settings. Tuning XGBoost with 50 trials means about 50 such fits.

Times depend on the data as much as on its size, and a 5-fold cross-validation takes about five times longer. Explore with `compact=True`, and set `verbose=1` to see progress. In full-mode regression, memory grows quickly with the number of rows: we measured {{MEM_GB}} GB at {{MEM_ROWS}} rows.

## Known limits

- Fit the model on another sample of the same data and most rules will change. Over ten splits of the dataset above, the models with `max_rules=6` used 11 different columns, and only one column appeared in all ten. Read the rules as a description of this model, not as facts about the world.
- Two rules can use the same feature or related features, and a single rule can then point the wrong way. Add up their points before you judge an effect.
- Probabilities are not recalibrated.
- There is no support for sample weights, monotonic constraints or prediction intervals.
- The result depends on the order of the rows, because the cross-validation splits do.

## Status

This is version 0.1.0, maintained by one person. Until 1.0, a new version may produce different models from the same data. The [changelog](https://github.com/LeoLaborie/rampboost/blob/main/CHANGELOG.md) says when it does.

## Learn more

- [Guide](https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md): read a model, categories, more than two classes, repeated measurements, saving a model, all parameters, the JSON format
- [How it works, with references](https://github.com/LeoLaborie/rampboost/blob/main/docs/how-it-works.md)
- [Contributing and reporting a bug](https://github.com/LeoLaborie/rampboost/blob/main/CONTRIBUTING.md)

The closest published method we know is [orthogonal gradient boosting](https://arxiv.org/abs/2402.15691) (Yang et al., 2024), which learns rules with hard cut-offs. Independent implementation, written from the published literature on fuzzy rules and boosting. Not affiliated with any commercial product.

To cite rampboost, use the "Cite this repository" button on GitHub. License: [Apache-2.0](https://github.com/LeoLaborie/rampboost/blob/main/LICENSE).
