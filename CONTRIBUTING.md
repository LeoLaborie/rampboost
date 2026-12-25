# Contributing

One person maintains rampboost in their spare time, about once a month. Expect a first reply
within four weeks. If you need a fix sooner, please fork: the license allows it.

## Report a bug

Open an issue with a short script that shows the problem, on made-up data or on a dataset from
scikit-learn, and the versions you use. A bug that can be reproduced gets fixed first. Do not post
private data.

Security problems go through [a private report](.github/SECURITY.md), not an issue.

## Propose a change

- Small fixes to code, tests or documentation: open a pull request directly.
- New options or features: open an issue first. Many will be declined, to keep the package small.
- Changes that alter predictions, even slightly: open an issue first. They need new benchmark
  results and wait for the next minor version.

Only send code that you have read and run.
Contributions are accepted under the project license, Apache-2.0.

## Run the tests

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/LeoLaborie/rampboost
cd rampboost
uv run pytest -n auto
uv run ruff check
uv run ruff format
```

The tests train real models, so they take several minutes. If you change `docs/figures/ramp.py`, run
`uv run --group docs python docs/figures/ramp.py` and commit the new image.

If a change alters what the code in the README or the guide prints, run
`uv run python tests/test_readme.py --write` and read the diff before you commit it.

`tests/test_reference.py` compares nine small models with recorded outputs. If a change is meant to
alter models, record them again with `uv run python tests/test_reference.py --write` and say so in
the changelog.

## Rules for the code in `src/rampboost/_core`

In this folder:

- every function, class and constant has a name that no other module of the folder uses;
- modules import each other by name (`from ._search import _search`), without `as`;
- no import inside a function, and no `warnings`, `logging`, `json`, `getattr` or `setattr`.

`tests/test_core_layout.py` checks these rules. Input checks, warnings, thread limits and export
belong in the modules outside `_core`.

## Versions

- Last number (0.1.0 to 0.1.1): models do not change. The same data in the same row order, with the
  same settings, seed, library versions and machine, give the same model.
- Middle number (0.1.1 to 0.2.0): models or predictions can change. The
  [changelog](CHANGELOG.md) says what changed under "Changed models".
