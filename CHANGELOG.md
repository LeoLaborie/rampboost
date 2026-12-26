# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The same data in the same row order, with the same settings, seed, library versions and machine,
give the same model. Models can change between minor versions (0.1 to 0.2). Those changes are listed
under "Changed models". A saved model is only supported with the version that created it.

## [Unreleased]

## [0.1.0] - 2027-01-01

First public release.

### Added

- `RampBoostRegressor` and `RampBoostClassifier` (two classes), which work with scikit-learn
  pipelines, cross-validation and grid search.
- `compact=True`: at most 30 rules, at most 3 conditions per rule, and one number as the
  conclusion of each rule.
- `max_rules`: an upper limit on the number of rules, in both modes.
- Missing values (NaN) are accepted, so you do not need to fill them in first.
- `groups` in `fit`, to keep related rows together in the internal cross-validation.
- `rules_text()`: the rules as text, with column names. `explain_text()`: what each rule adds to
  the prediction of one row (compact mode). `export_rules()`: the exact model, ready for JSON.
- `threshold`, for the classifier: a probability, or `"f1_macro"` to let `fit` choose it.
- `n_threads` (1 by default) and `verbose` (0 by default).

### Known limits

- No multiclass classification, no sample weights, no text columns. Encode categories first.
- One fit takes much longer than one fit of XGBoost. See the README for measured times.

[Unreleased]: https://github.com/LeoLaborie/rampboost/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/LeoLaborie/rampboost/releases/tag/v0.1.0
