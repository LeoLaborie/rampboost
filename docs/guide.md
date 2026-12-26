# Guide

- Read: [a model](#read-a-model), [one prediction](#a-prediction-explained), [a regression model](#a-regression-model), [what the rules do not say](#what-the-rules-do-not-say)
- Fit: [choose max_rules](#choose-max_rules), [text and category columns](#text-and-category-columns), [more than two classes](#more-than-two-classes), [repeated measurements](#repeated-measurements), [missing values](#missing-values), [change the threshold](#change-the-threshold), [it takes too long](#it-takes-too-long)
- Use elsewhere: [save a model](#save-a-model), [rules as JSON](#rules-as-json)
- Look up: [parameters](#parameters)

The code on this page runs from top to bottom. It starts with the data of the README:

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split

from rampboost import RampBoostClassifier, RampBoostRegressor

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target_names[data.target]  # "benign" or "malignant"
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
```

## Read a model

Start from the number on the first line. Each rule adds its points, in full or in part. A total above 0 means the class named there.

```python
model = RampBoostClassifier(compact=True, max_rules=2).fit(X_train, y_train)
print(model.rules_text())
```

```
score = 4.80 + the points of each rule. Above 0: class 'malignant'.
R1  -7.20  IF worst area is low(685..1087) AND worst concave points is low(0.0989..0.241)
R2  -3.79  IF mean texture is low(18.8..21.6) AND worst concave points is low(0.0989..0.241)
```

- `low(685..1087)` is a ramp ([figure](../README.md#reading-a-rule)). It is worth 1 below 685, 0 above 1087, and follows a straight line in between: 0.5 at 886. `high` is the reverse. This number is called the membership: how much the row meets the condition, from 0 to 1.
- Beyond its ends, a ramp is flat: a worst area of 4254, the largest in this data, counts like 1087. Now and then an end lies outside the data, such as a negative price. No row then reaches a membership of exactly 0, or exactly 1, on that side.
- `AND` multiplies. A row at 0.5 on the first condition and 0.8 on the second gets 0.4 times the points of the rule.
- `1 / (1 + exp(-total))` is the probability of the class named on the first line.
- A column with only two values usually reads `sex = 1`.

For a full model, `rules_text()` prints a summary: it leaves out the linear formulas and only counts the prototype rules, which say `IF the row is near this training row` ([details](how-it-works.md#what-full-mode-adds)). There, `shape(8 points from 19.6 to 35.4)` is a line through 8 points instead of a ramp. A full model can be large: each rule can have two more numbers per column.

## A prediction, explained

`explain_text` shows what each rule of a compact model adds for one row, with the largest effect first. Here the 6-rule model of the README makes a mistake:

```python
model = RampBoostClassifier(compact=True, max_rules=6).fit(X_train, y_train)
print("true class:", y_test[13])
print(model.explain_text(X_test.iloc[[13]]))
```

```
true class: benign
score +0.599, probability of class 'malignant' 0.65, predicted class 'malignant'
start  +0.436
R1      +3.92  = 0.904 x +4.33   worst area = 1032, high(517..1087)
R2      -3.42  = 1.000 x -3.42   worst concave points = 0.08436, low(0.0989..0.1614)
R4      +2.94  = 1.000 x +2.94   area error = 46.61, high(17.9..44.9)
R5      -2.04  = 0.971 x -2.11   worst symmetry = 0.2527, low(0.248..0.406)
R3      -1.24  = 0.393 x -3.15   mean texture = 19.46, low(16.17..21.6)
no effect: R6
```

`0.904 x +4.33` is the membership times the points of the rule. The two area columns (R1, R4) speak for "malignant", the three others against it.

## A regression model

The points are in the unit of the target, here a score of how far the disease has progressed after one year.

```python
X_diabetes, y_diabetes = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
model = RampBoostRegressor(compact=True, max_rules=6).fit(X_diabetes, y_diabetes)
print(model.rules_text())
print()
print(model.explain_text(X_diabetes.iloc[[0]]))
```

```
prediction = 55.5 + the points of each rule.
R1  +66.4  IF bmi is high(23.2..34.3)
R2  +56.6  IF s5 is high(4.28..5)
R3  +42.3  IF bp is high(93..119)
R4  +35.9  IF s3 is low(40.2..70.9)
R5  +25.7  IF s6 is high(98..111)
R6  +19.9  IF sex = 1

prediction 203.4
start  +55.5
R1     +53.2  = 0.802 x +66.4   bmi = 32.1, high(23.2..34.3)
R2     +45.8  = 0.809 x +56.6   s5 = 4.86, high(4.28..5)
R4     +35.9  = 1.000 x +35.9   s3 = 38, low(40.2..70.9)
R3     +13.1  = 0.308 x +42.3   bp = 101, high(93..119)
no effect: R5, R6
```

Longer models often have several rules on one column:

```python
model = RampBoostRegressor(compact=True).fit(X_diabetes, y_diabetes)
print("\n".join(line for line in model.rules_text().splitlines() if "bmi" in line))
```

```
R1   +45.9  IF bmi is high(32.28..35.38)
R2   +42.7  IF bmi is high(26.86..28.27)
R6   +33.6  IF bmi is high(19.6..35.4)
R8   +25.0  IF bmi is low(28.27..30.3)
```

Read alone, R8 says that a low bmi raises the prediction. To see the effect of the whole column, change it in one row and predict:

```python
row = X_diabetes.iloc[[0]]
for bmi in (20, 28, 30, 36):
    print(f"bmi {bmi}: {model.predict(row.assign(bmi=bmi))[0]:.1f}")
```

```
bmi 20: 163.6
bmi 28: 215.1
bmi 30: 206.2
bmi 36: 259.9
```

Together, the four rules raise the prediction by 96 between a bmi of 20 and 36. The dip near 30 may be noise.

## Choose max_rules

Try 10, then lower it while the score holds. The table shows the compact mode with `max_rules` at 3, 6, 10 and 30, on small datasets, as the mean of five random splits. Macro F1 is the F1 score averaged over the two classes: higher is better. RMSE, the root mean squared error, is in the unit of the target: lower is better.

| Data | 3 | 6 | 10 | 30 |
|---|---|---|---|---|
| breast cancer (macro F1) | 0.941 | 0.941 | 0.950 | 0.956 |
| wine, class_1 or not (macro F1) | 0.915 | 0.930 | 0.958 | 0.963 |
| simulated classes, 800 rows (macro F1) | 0.884 | 0.900 | 0.913 | 0.915 |
| diabetes (RMSE) | 57.2 | 57.2 | 56.0 | 55.8 |
| simulated regression, 500 rows (RMSE) | 2.02 | 1.70 | 1.24 | 1.21 |

Here, 10 rules score almost as well as 30. With 3 rules, the error grows a little for `diabetes` and by more than half for the simulated regression.

On your data, compare a few values:

```python
from sklearn.model_selection import cross_val_score

for max_rules in (10, 5, 2):
    model = RampBoostRegressor(compact=True, max_rules=max_rules)
    scores = cross_val_score(model, X_diabetes, y_diabetes, scoring="neg_root_mean_squared_error")
    print(f"at most {max_rules:2} rules: RMSE {-scores.mean():.1f}")
```

```
at most 10 rules: RMSE 56.4
at most  5 rules: RMSE 56.6
at most  2 rules: RMSE 56.9
```

Here, going from 10 rules to 2 raises the error by about 1%.

## Text and category columns

Turn them into 0/1 columns with `OneHotEncoder`. `set_output` keeps the column names in the rules.

```python
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# Simulated: heat helps from 20 degrees on, at the north site only
rng = np.random.default_rng(0)
site = rng.choice(["north", "south", "west"], 300)
temperature = rng.uniform(10, 40, 300)
output = 50 + np.where(site == "north", (temperature - 20).clip(0, 10), 0) + rng.normal(0, 1, 300)
batches = pd.DataFrame({"site": site, "temperature": temperature})

encoder = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["site"]),
    remainder="passthrough",
    verbose_feature_names_out=False,
).set_output(transform="pandas")
model = make_pipeline(encoder, RampBoostRegressor(compact=True, max_rules=3))
model.fit(batches, output)
print(model[-1].rules_text())
```

```
prediction = 49.95 + the points of each rule.
R1  +3.99  IF site_north = 1 AND temperature is high(23.9..30.3)
R2  +3.34  IF site_north = 1 AND temperature is high(20.06..25.9)
R3  +2.69  IF site_north = 1 AND temperature is high(16.8..30.4)
```

Together, the three rules add 10 points above 30 degrees, which is the effect we simulated.

The rules see the encoded columns, so encode a row before you explain it:

```python
row = model[:-1].transform(batches.iloc[[3]])
print(model[-1].explain_text(row))
```

```
prediction 59.38
start  +49.95
R1      +3.54  = 0.888 x +3.99   site_north = 1; temperature = 29.58, high(23.9..30.3)
R2      +3.34  = 1.000 x +3.34   site_north = 1; temperature = 29.58, high(20.06..25.9)
R3      +2.54  = 0.943 x +2.69   site_north = 1; temperature = 29.58, high(16.8..30.4)
```

The exported rules use these columns too: a program that reads them must build `site_north` itself.

- Conditions on categories often end in `= 0`. `site_north = 0` means any site but north, which can be most rows.
- A missing category gets a column of its own, such as `site_nan`, if the training rows had one. If not, a missing or unknown category becomes 0 in every column, without a warning: the model reads it as none of the known sites. The average membership described under [missing values](#missing-values) does not apply to it.
- For a pandas or polars data frame, `fit` names the columns to convert. In a numpy array of text, numbers such as `"10"` are converted, and other text gives the error `could not convert string to float`.
- If a text column holds numbers, use `pandas.to_numeric` instead (`DataFrame.cast` with polars).
- Turn dates into numbers, such as days since a start date.
- Encode number codes too (1 = north, 2 = south). A ramp from 1 to 2 would treat them as sizes.

## More than two classes

Train one model per class with `OneVsRestClassifier`:

```python
from sklearn.multiclass import OneVsRestClassifier

wine = load_wine(as_frame=True)
model = OneVsRestClassifier(RampBoostClassifier(compact=True, max_rules=3))
model.fit(wine.data, wine.target_names[wine.target])
print("rules for", model.classes_[0])
print(model.estimators_[0].rules_text())
```

```
rules for class_0
score = -7.60 + the points of each rule. Above 0: class 1.
R1  +6.12  IF alcohol is high(12.53..13.26) AND flavanoids is high(1.43..2.35)
R2  +3.76  IF hue is low(1.131..1.331) AND proline is high(596..784)
R3  +3.05  IF flavanoids is high(1.29..2.25) AND proline is high(544..922)
```

In this text, "class 1" means "this class" and class 0 is all the others. `OneVsRestClassifier` compares the scores of the models, so `threshold` has no effect there.

## Repeated measurements

If several rows come from the same patient, machine or batch, give `fit` one identifier per row in `groups`. Otherwise its internal cross-validation has rows of one patient on both sides, and it keeps rules that recognize the patient.

Exact copies of rows, after a join or oversampling, have the same effect: the model learns noise, and can predict new rows worse than the mean of `y` does, without a warning. Drop the copies, or give all copies of a row the same identifier.

```python
from sklearn.model_selection import GroupKFold, cross_validate

# Simulated: 40 patients, 6 visits each. Each patient has a level of their own.
rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 6)
visits = pd.DataFrame(
    {
        "age": rng.integers(20, 80, 40)[patient],
        "weight": rng.normal(75, 12, 40).round(1)[patient],
        "dose": rng.uniform(0, 10, 240).round(1),
    }
)
level = rng.normal(0, 3, 40)[patient]
response = 100 + 0.2 * visits["age"] + 2 * visits["dose"] + level + rng.normal(0, 1, 240)

for name, params in [("without groups", None), ("with groups", {"groups": patient})]:
    result = cross_validate(
        RampBoostRegressor(compact=True, max_rules=10),
        visits,
        response,
        cv=GroupKFold(3),
        groups=patient,  # for the splits of cross_validate
        params=params,  # for fit
        return_estimator=True,
    )
    rules = [model.n_rules_ for model in result["estimator"]]
    print(f"{name}: {rules} rules, R2 on new patients {result['test_score'].mean():.1f}")
```

```
without groups: [10, 10, 10] rules, R2 on new patients 0.7
with groups: [2, 3, 3] rules, R2 on new patients 0.8
```

`GridSearchCV.fit(X, y, groups=...)` uses the groups for its own splits and does not pass them on to the model. For that, scikit-learn needs metadata routing:

```python
import sklearn
from sklearn.model_selection import GridSearchCV

with sklearn.config_context(enable_metadata_routing=True):
    search = GridSearchCV(
        RampBoostRegressor(compact=True).set_fit_request(groups=True),
        {"max_rules": [2, 5]},
        cv=GroupKFold(3),
    )
    search.fit(visits, response, groups=patient)
print(search.best_params_)
```

```
{'max_rules': 2}
```

Three steps of a full regression model ignore `groups` ([which ones](how-it-works.md#cross-validation-and-groups)). `max_rules=100` avoids two of them, and `compact=True` all three.

## Missing values

Leave them as NaN in numeric columns ([categories](#text-and-category-columns) are different). When a value is missing, a ramp counts as its average membership over the training rows. The text shows that number if the column had missing values during `fit`:

```python
rng = np.random.default_rng(0)
X_holes = X_train.mask(rng.random(X_train.shape) < 0.2)  # remove 20% of the values
model = RampBoostClassifier(compact=True, max_rules=6).fit(X_holes, y_train)
print(model.rules_text())
```

```
score = -0.981 + the points of each rule. Above 0: class 'malignant'.
R1  +3.20  IF worst radius is high(13.1..19.5, missing: 0.42)
R2  +3.11  IF area error is high(23.5..45.5, missing: 0.35)
R3  +2.98  IF worst perimeter is high(68..127, missing: 0.55)
R4  -2.84  IF worst concave points is low(0.102..0.166, missing: 0.62)
R5  -2.74  IF worst concavity is low(0.121..0.385, missing: 0.51)
R6  -2.28  IF worst texture is low(21.4..29.4, missing: 0.51)
```

If the absence itself is informative, a rule can say `IF x is missing`. This needs at least 5 training rows with the value, and 5 or 2% of the rows without it, whichever is more.

## Change the threshold

`threshold` is the probability above which `predict` returns the second class, `classes_[1]`. Lower it when missing that class costs more than a false alarm:

```python
from sklearn.metrics import confusion_matrix

for threshold in (0.5, 0.1):
    model = RampBoostClassifier(compact=True, max_rules=6, threshold=threshold)
    model.fit(X_train, y_train)
    counts = confusion_matrix(y_test, model.predict(X_test))
    print(f"threshold {threshold}: {counts[1, 0]} malignant missed, {counts[0, 1]} false alarms")
```

```
threshold 0.5: 2 malignant missed, 2 false alarms
threshold 0.1: 0 malignant missed, 16 false alarms
```

The rules and probabilities stay the same. To change the threshold of a fitted model without training it again:

```python
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import FixedThresholdClassifier

model = RampBoostClassifier(compact=True, max_rules=6).fit(X_train, y_train)
careful = FixedThresholdClassifier(FrozenEstimator(model), threshold=0.1).fit(X_train, y_train)
print(confusion_matrix(y_test, careful.predict(X_test))[1, 0], "malignant missed")
```

```
0 malignant missed
```

`threshold="f1_macro"` lets `fit` pick the threshold on held-out scores, to raise the F1 score averaged over the two classes. It only does so when the F1 score of one of the two classes is below 0.8 in cross-validation, and keeps 0.5 otherwise. `threshold_` holds the result.

## Save a model

Use joblib, and load the file with the same version of rampboost:

```python
import joblib

joblib.dump(model, "model.joblib")
print((joblib.load("model.joblib").predict(X_test) == model.predict(X_test)).all())
```

```
True
```

- Another version gives a warning, and its predictions may be wrong.
- Never load a joblib or pickle file from someone you do not trust: loading it can run any code.
- Every model contains values from the training data: often the ends of the ramps and, in a saved file, the smallest and largest value of each column. A full model can contain whole rows. Do not share it if they are private.

## Rules as JSON

`export_rules()` returns the exact model as a dictionary, to compute predictions in another language or without rampboost.

```python
import json

columns = ["bmi", "s5"]
model = RampBoostRegressor(compact=True, max_rules=1).fit(X_diabetes[columns], y_diabetes)
exported = model.export_rules()
print(json.dumps(exported, indent=2))
```

```
{
  "format": "rampboost-rules",
  "format_version": 1,
  "rampboost_version": "0.1.0",
  "task": "regression",
  "features": [
    {
      "name": "bmi"
    },
    {
      "name": "s5"
    }
  ],
  "intercept": 74.73378963964097,
  "rules": [
    {
      "conditions": [
        {
          "feature": "bmi",
          "kind": "high",
          "start": 15.522254343115684,
          "end": 38.36926080276143,
          "if_missing": 0.4743110136855395
        },
        {
          "feature": "s5",
          "kind": "high",
          "start": 3.699046941417669,
          "end": 4.954820580854001,
          "if_missing": 0.6786643665378711
        }
      ],
      "weight": 222.38670349000117
    }
  ]
}
```

[`examples/score_from_json.py`](../examples/score_from_json.py) reads this format, for both modes, with the Python standard library only. Download it first, because the package does not contain it. It prints one line per row, and an empty cell is a missing value:

```python
with open("rules.json", "w") as file:
    json.dump(exported, file)
X_diabetes[columns].head(3).to_csv("rows.csv", index=False)
print(model.predict(X_diabetes[columns].head(3)))
```

```
[223.88729323  83.81433538 187.78193364]
```

```bash
python score_from_json.py rules.json rows.csv
```

```
223.88729322532868
83.8143353751997
187.78193363943
```

The value of a rule, and the total:

```
value = product(memberships) * (weight + sum(slope * input))
total = intercept + sum(values of rules)
        + factor * exp(clip(exp_part.intercept + sum(values of exp_part.rules), low, high))
```

A rule whose product is 0 adds 0, even if a huge input makes its sum infinite. The second line of the total only exists if the file has an `exp_part`. For two classes, the total is the score: predict `classes[1]` if it is above `score_threshold`.

Conditions. `if_missing` is the membership of a missing value.

| `kind` | Fields | Membership of x |
|---|---|---|
| `high` | `start`, `end`, `if_missing` | `clip((x - start) / (end - start), 0, 1)` |
| `low` | the same | 1 minus the line above |
| `missing` | none | 1 if x is missing, else 0 |
| `shape` | `x`, `membership`, `if_missing` | straight lines between the points, constant beyond both ends |
| `near` | `center`, `width` | `exp(-((x - center) / width)^2 / 2)`, with the `mean` of the feature for a missing x |

Slopes. Only full models have them, and `shape` and `near` conditions as well.

| `on` | Input | If x is missing |
|---|---|---|
| `value` | `clip(x, min, max) - mean` | 0 |
| `rank` | straight lines between the points of `rank` (`x`, `score`), constant beyond both ends | 0 |
| `offset` | `x - center`, from the `near` condition on the same feature | `mean - center` |

`min`, `max`, `mean` and `rank` are stored with the feature when a slope needs them.

If `X` is an array, or if no column name is text, the rules call the columns `x0`, `x1` and so on, by position. `predict` can then not check their order. A mix of text and numbers is an error. In a data frame, `X.columns = X.columns.astype(str)` solves both.

## It takes too long

Use `compact=True`: it skips the slow steps. Then set `verbose=1` to see where the time goes:

```python
RampBoostRegressor(compact=True, max_rules=6, verbose=1).fit(X_diabetes, y_diabetes)
```

```
[rampboost     0.0 s] cross-validating rule paths: 442 rows, 636 candidate conditions, 6 settings, 10 folds
[rampboost     0.4 s] chosen: 6 rules, at most 1 condition each
[rampboost     0.4 s] trying rule swaps
[rampboost     0.4 s] moving the ends of the ramps
[rampboost     0.6 s] fitting the final rules on all rows
[rampboost     0.6 s] done: 6 rules
```

- The longest step is usually the cross-validation at the start or, in full-mode regression, the last step, which learns the prototype rules. A lower `max_rules` shortens both.
- Columns cost time too, and each category adds one. `OneHotEncoder(min_frequency=20)` groups the rare ones.
- More threads help little on small data, and can make `fit` slower. To use all cores, run several fits at once, with `cross_val_score(..., n_jobs=-1)`.
- Do not call `fit` in a thread of a program that is busy in Python, such as a web server. Python runs one thread at a time, so `fit` can take 100 times longer. Use a separate process.
- Ctrl-C stops `fit` and loses the model, including the one from an earlier `fit` of the same object.

## What the rules do not say

- They do not name causes. A rule on `worst area` says that this column helps the prediction, next to the other rules.
- They are not the only description. On another sample of the same data, most rules change ([measured in the README](../README.md#known-limits)).
- Their points do not rank the columns. A rule with many points may apply to few rows, and two columns that carry the same information share the points. For a ranking, use scikit-learn's `permutation_importance` on test rows.

## Parameters

| Parameter | Default | Values and effect |
|---|---|---|
| `compact` | `False` | `True`: at most 30 rules, at most 3 conditions per rule, and a fixed number of points per rule. `False`: the full model, built for accuracy |
| `max_rules` | `None` | Largest number of rules, all kinds included. 1 to 30 with `compact=True`, else 1 to 200 for regression and 1 to 100 for classification. `None` means the largest allowed value |
| `threshold` | `0.5` | Classifier only. A number between 0 and 1, or `"f1_macro"`. Changes `predict`, not the scores or probabilities |
| `random_state` | `0` | Seed of the internal cross-validation. `None` gives a new seed at each `fit` |
| `n_threads` | `1` | Largest number of threads for each linear algebra library, in `fit` and `predict`. numpy and scipy often bring one library each, so values above 1 can use more cores than that. It can lower the current setting, never raise it. The limit applies to the whole Python process while the call runs, and calls that overlap share the limit of the first one. `None` sets no limit |
| `verbose` | `0` | Any other value prints progress. The model does not change |

The same data in the same row order, with the same settings, seed, library versions and machine, give the same model.
