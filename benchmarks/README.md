# Benchmarks

rampboost against five other models on 206 public datasets, with the code to run everything again.

The datasets, folds, scores and counting rules below were fixed on 2026-12-25, before any score of this version. A pilot (one fold of twenty datasets) then led to four changes: a stop after 4 hours for a fit that is stuck, a second run, alone, for a fit that was too slow next to others, a call of Kumo Tabular that needs less memory, and the time estimate.

## Results

{{BENCHMARK_TABLES}}

{{SPEED_TABLE}}

## Before you use these numbers

- **This is not an independent test.** Earlier versions of rampboost were scored on most of these datasets, and some of those scores guided the design. The column `used_to_develop` of [datasets.csv](datasets.csv) says `yes` when scores on a dataset, or on a copy of its rows, guided a choice before the algorithm was frozen. That is 116 datasets of 206. Expect optimistic scores on them.
- **The other 90 datasets do not make an independent test either.** Only 2 regression and 12 binary datasets are marked `no`, too few to draw a conclusion. All 76 simulated datasets are marked `no`, but earlier versions were scored on most of them.
- **Missing values are not tested.** They are removed for every model before the folds are made.
- **Categories are turned into 0/1 columns for every model.** Models that read categories directly, such as XGBoost, LightGBM and EBM, lose that advantage here.
- **Some test rows are not new.** In about a quarter of the datasets, some test rows have the same inputs as a training row. We kept them, for every model.
- **Tuning is light.** XGBoost and LightGBM get 50 trials on one split. A longer search could raise their scores. Another search can also move the score of one dataset by more than 0.005, in either direction.
- **Some datasets are near copies of others**, for example `197_cpu_act` and `573_cpu_act`, or `chess` and `kr_vs_kp`. We kept the published list as it is, so a count of datasets is not a count of independent results.
- **Times in `scores.csv` are rough.** Several fits ran at once on the same machine. `timing.csv` has the times measured one fit at a time.

## Protocol

### Datasets

- [PMLB](https://github.com/EpistasisLab/pmlb) is a public collection of tables. We use the 216 datasets chosen by [Billa et al.](https://arxiv.org/abs/2601.00428), without the 10 that have more than 25,000 rows after preparation. That leaves 206: 128 for regression and 78 for binary classification.
- The size limit was set before the scores, because of the training time of rampboost. It applies to every model.
- 76 of the regression datasets are simulated with the formulas of Friedman (`*_fri_c*`) and Strogatz (`strogatz_*`). They are the kind of smooth target rampboost is built for, so they have a table of their own. A few other simulated datasets, such as `229_pwLinear`, stay in the main table.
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
- We publish three groups, all of them: regression, simulated regression, and binary classification. The first and the third are also counted on their datasets marked `no` in `used_to_develop`. The second has no other dataset.

## Run it again

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/), and about 24 GB of memory for Kumo Tabular. The whole benchmark takes 60 to 100 hours of CPU time, estimated on twenty datasets before the run.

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
- The scripts refuse to mix versions in the result files. The version of rampboost ends with a checksum of its code, for example `0.1.0+1a2b3c4d`, because the code can change under the same number.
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
| `datasets.csv` | the datasets: rows and columns after preparation, sha256 sum, `synthetic`, `used_to_develop` |
| `download.py`, `folds.py` | the data, its preparation and the folds |
| `models.py` | every model and its settings |
| `run.py` | runs the fits and writes `results/scores.csv` |
| `timing.py` | training time and memory by size of the data, `results/timing.csv` |
| `max_rules.py` | score of the compact mode by `max_rules`, `results/max_rules.csv` |
| `tables.py` | makes every table from `results/` |
| `requirements.txt`, `requirements-kumo.txt` | exact versions of the two environments |
| `results/environment.json` | machine, and versions of every package in the two environments |
