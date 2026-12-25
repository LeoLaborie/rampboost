# Benchmarks

rampboost against five other models on 206 public datasets, with the code to run everything again.

The protocol below was written on 2026-12-25, before any score of this version was computed.

## Results

{{BENCHMARK_TABLES}}

{{SPEED_TABLE}}

## Before you use these numbers

- **This is not an independent test.** Earlier versions of rampboost were scored on most of these datasets, and some of those scores guided the design. The column `used_to_develop` of [datasets.csv](datasets.csv) says `yes` when scores on a dataset, or on a copy of its rows, guided a choice before the algorithm was frozen. That is 116 datasets of 206. Expect optimistic scores on them. `no` does not mean that we never looked at the dataset.
- **Missing values are not tested.** They are removed for every model before the folds are made.
- **Categories are turned into 0/1 columns for every model.** Models that read categories directly, such as LightGBM and EBM, lose that advantage here.
- **Tuning is light.** XGBoost and LightGBM get 50 trials on one split. A longer search could raise their scores.
- **Some datasets are near copies of others**, for example `197_cpu_act` and `573_cpu_act`, or `chess` and `kr_vs_kp`. We kept the published list as it is, so a count of datasets is not a count of independent results.
- **Times in `scores.csv` are rough.** Several fits ran at once on the same machine. `timing.csv` has the times measured one fit at a time.

## Protocol

### Datasets

- [PMLB](https://github.com/EpistasisLab/pmlb) is a public collection of tables. We use the 216 datasets chosen by [Billa et al.](https://arxiv.org/abs/2601.00428), without the 10 that have more than 25,000 rows after preparation. That leaves 206: 128 for regression and 78 for binary classification.
- The size limit was set before the scores, because of the training time of rampboost. It applies to every model.
- 76 of the regression datasets are simulated with the formulas of Friedman (`*_fri_c*`) and Strogatz (`strogatz_*`). They are the kind of smooth target rampboost is built for, so they have a table of their own. A few other simulated datasets, such as `229_pwLinear`, stay in the main table.
- `download.py` takes the tables from one fixed commit of PMLB and checks the sha256 sum of each file.

### Preparation and folds

`folds.py` follows the preparation described by Billa et al.:

1. Remove the columns with more than 30% of missing values, then the rows that still have a missing value.
2. Turn each column of whole numbers with at most 10 different values into 0/1 columns, one per value, without the first value.
3. Split the rows into 4 parts at random (seed 2025). In classification, each part has the same share of each class. Each part is the test set once, and the other three are the training set. These four splits are called folds.
4. Subtract the median of each other column and divide by its interquartile range (the distance between the first and the third quarter of the values). In regression, do the same to the target. Both numbers come from the training rows.

### Models

| Name in `scores.csv` | Model and settings |
|---|---|
| `rampboost` | full mode, default settings |
| `rampboost-compact` | `compact=True`, other settings at their defaults |
| `linear` | ridge regression or logistic regression on standardized columns, penalty chosen by cross-validation on the training rows |
| `xgboost`, `lightgbm` | 50 trials of Optuna on one 67/33 split of the training rows, then one fit on all of them |
| `ebm` | EBM, the additive model of [interpret](https://github.com/interpretml/interpret), default settings, interactions included |
| `kumo` | [Kumo Tabular](https://github.com/NVIDIA/structured-data-models), a model pretrained on other tables, size `small`, 8 estimators, no tuning |

`models.py` has the exact settings, with the reason for each choice. No setting is chosen by hand for one dataset.

### Limits

- One fit is one process with one thread. It may use one hour of CPU time and 8 GB of memory, tuning and predictions included.
- Kumo Tabular may use 16 GB. It reads all the rows at once and needs more memory than the others on wide tables. A dataset that it cannot finish leaves its comparison, so we gave it more room.
- A fit over a limit is stopped and counts as a failure. It is not tried again. The same goes for a fit that has not finished 4 hours after its start: a process that is stuck uses no CPU time.
- When the machine itself runs short of memory, the latest fit is stopped and run again later, alone. That is not a failure of the model.

### Scores

- Regression: R², the share of the variance of the target that the model explains. 1 is perfect, 0 is as good as the mean, and it can be negative.
- Classification: macro F1, the F1 score of each class, averaged over the two classes. Every model predicts the class with a probability above 0.5.
- The score of a model on a dataset is the median of its 4 folds.
- `scores.csv` also has the root mean squared error (`rmse`, in units of the interquartile range of the target) and the area under the ROC curve (`auc`).

### Counting

- Two models tie on a dataset when their scores differ by less than 0.005. This number was set in advance.
- A dataset where one fold of rampboost failed counts as a loss against every model that finished its 4 folds.
- A dataset where only the other model failed leaves the count of that pair. So does a dataset where both failed.
- Median differences use the datasets that both models finished.
- Every failure stays in `scores.csv`, with its reason.
- We publish three groups, all of them: regression, simulated regression, and binary classification. Each one is also counted on the datasets marked `no` in `used_to_develop`.

## Run it again

You need Linux and [uv](https://docs.astral.sh/uv/). The whole benchmark takes 70 to 100 hours of CPU time, estimated on twenty datasets before the run.

```bash
git clone https://github.com/LeoLaborie/rampboost
cd rampboost
uv venv -p 3.11 ../bench-env
uv pip install -p ../bench-env -r benchmarks/requirements.txt .
uv venv -p 3.11 ../kumo-env
uv pip install -p ../kumo-env -r benchmarks/requirements-kumo.txt

../bench-env/bin/python benchmarks/tables.py  # the tables of this page, from our results

rm benchmarks/results/*.csv  # our results: the scripts keep the lines they find there
../bench-env/bin/python benchmarks/download.py
../bench-env/bin/python benchmarks/run.py --jobs 8 --python-kumo ../kumo-env/bin/python
../bench-env/bin/python benchmarks/timing.py
../bench-env/bin/python benchmarks/max_rules.py
../bench-env/bin/python benchmarks/tables.py
```

- `run.py` runs only the fits that have no line in `results/scores.csv`. You can stop it with Ctrl-C and start the same command again. To repeat one fit, delete its line.
- Kumo Tabular downloads its weights from Hugging Face the first time. Without `--python-kumo`, its lines say `not run`.
- It starts the longest fits first, and no fit that would leave less than 3 GB of memory free.
- `--models` and `--datasets` run a part of the benchmark. `--pilot` runs one fold of ten datasets and writes to `runs/pilot/`, not to `results/`.
- Run `timing.py` on a machine that does nothing else.

One fit alone, for example fold 0 of `1027_ESL`:

```bash
OMP_NUM_THREADS=1 ../bench-env/bin/python benchmarks/models.py 1027_ESL 0 xgboost
```

## Files

| File | Content |
|---|---|
| `datasets.csv` | the datasets: rows and columns after preparation, sha256 sum, `synthetic`, `used_to_develop` |
| `download.py`, `folds.py` | the data, its preparation and the folds |
| `models.py` | every model and its settings |
| `run.py` | runs the fits and writes `results/scores.csv` |
| `timing.py` | training time and memory by size of the data, `results/timing.csv` |
| `max_rules.py` | score of the compact mode by `max_rules`, `results/max_rules.csv` |
| `tables.py` | makes every table from `results/` |
| `requirements.txt`, `requirements-kumo.txt` | exact versions of the two environments |
| `results/environment.json` | machine and versions of the run |
