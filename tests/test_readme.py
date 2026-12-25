"""What the README and the pages of docs/ say is true.

Every Python block of a page runs, from top to bottom, and must print the block that follows it.

    python tests/test_readme.py --write

runs the pages and writes the outputs that changed into them.
"""

import ast
import contextlib
import csv
import doctest
import inspect
import io
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import rampboost
from rampboost import RampBoostClassifier, RampBoostRegressor, _estimators

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
GUIDE = ROOT / "docs" / "guide.md"
PAGES = sorted(
    page
    for folder in ("", ".github", "docs", "benchmarks")
    for page in (ROOT / folder).glob("*.md")
)
SOURCES = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("examples/*.py")])

# The source distribution on PyPI has these tests, but not all the files that they read.
needs_repository = pytest.mark.skipif(
    not (ROOT / "benchmarks").is_dir(), reason="needs files that are only in the git repository"
)

# The printed numbers were made on this platform. The last digits can differ on another one.
SAME_PLATFORM = sys.platform == "linux" and platform.machine() == "x86_64"

BLOCK = re.compile(r"^```(\w*)\n(.*?)^```$", re.M | re.S)


def name(path):
    return str(path.relative_to(ROOT))


# ---- code blocks -----------------------------------------------------------------------------


def run_page(page):
    """Run the code of a page. Return (place of the output in the text, output shown, real output)."""
    text = page.read_text(encoding="utf-8")
    blocks = list(BLOCK.finditer(text))
    namespace, results = {"__name__": "page"}, []
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
        shutil.copy(ROOT / "examples" / "score_from_json.py", folder)
        for block, following in zip(blocks, [*blocks[1:], None], strict=True):
            language, code = block.groups()
            if language == "python":
                with contextlib.redirect_stdout(io.StringIO()) as stream:
                    exec(compile(code, name(page), "exec"), namespace)
                output = stream.getvalue()
            elif language == "bash" and code.startswith("python "):
                command = [sys.executable, *code.split()[1:]]
                output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
            else:
                continue
            is_output = (
                following and not following[1] and not text[block.end() : following.start()].strip()
            )
            assert is_output or not output, f"{name(page)} does not show the output of:\n{code}"
            if is_output:
                results.append((following.span(2), following[2], output))
    return text, results


def matches(shown, real):
    """The page shows the real output. It can replace lines with "..."."""
    shown, real = comparable(shown), comparable(real)
    if not SAME_PLATFORM:
        shown, real = without_numbers(shown), without_numbers(real)
    return doctest.OutputChecker().check_output(shown, real, doctest.ELLIPSIS)


def comparable(text):
    """The text without what changes from one run to the next."""
    text = re.sub(r"(\[rampboost) +[\d.]+ s\]", r"\1 TIME]", text)
    text = re.sub(r'(_version": )".*"', r"\1VERSION", text)
    # The last digits of a long number depend on the processor
    return re.sub(r"\d+\.\d{7,}", lambda number: f"{float(number[0]):.6g}", text)


def without_numbers(text):
    """The text with # for each number, and the rules in alphabetical order. Names and signs stay."""
    text = re.sub(r"\bR\d+\b", "R", text)
    text = re.sub(r"(?<!\w)\d+(\.\d+)?(e[+-]?\d+)?", "#", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    rules = iter(sorted(line for line in lines if line.startswith("R ")))
    return "\n".join(next(rules) if line.startswith("R ") else line for line in lines) + "\n"


@pytest.mark.parametrize("page", [README, GUIDE], ids=name)
def test_code_prints_what_the_page_shows(page):
    _, results = run_page(page)
    wrong = [
        f"shown:\n{shown}\nreal:\n{real}" for _, shown, real in results if not matches(shown, real)
    ]
    assert results and not wrong, "\n".join(wrong)


def test_docstring_examples():
    result = doctest.testmod(_estimators)
    assert result.attempted > 0 and result.failed == 0


# ---- numbers and tables ----------------------------------------------------------------------


@pytest.mark.skipif(not SAME_PLATFORM, reason="the README quotes numbers made on Linux x86-64")
def test_numbers_quoted_in_the_readme():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target_names[data.target]
    readme = " ".join(README.read_text(encoding="utf-8").split())

    scores, longer_scores, linear_scores = [], [], []
    columns, longer_sizes = Counter(), []
    for seed in range(10):
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed)
        model = RampBoostClassifier(compact=True, max_rules=6).fit(X_train, y_train)
        scores.append(model.score(X_test, y_test))
        longer = RampBoostClassifier(compact=True).fit(X_train, y_train)
        longer_scores.append(longer.score(X_test, y_test))
        longer_sizes.append(longer.n_rules_)
        linear = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
        linear_scores.append(linear.score(X_test, y_test))
        rules = model.export_rules()["rules"]
        columns.update({c["feature"] for rule in rules for c in rule["conditions"]})
        if seed == 0:
            assert f"s for {len(X_train)} rows" in readme
            assert f"It classifies {scores[0]:.0%} of the {len(X_test)} test rows" in readme
            assert f"the largest `worst area` is {X_train['worst area'].max():.0f}" in readme

    assert (
        f"Over ten random splits, models with `max_rules=6` average {np.mean(scores):.1%}, compact "
        f"models without `max_rules` ({min(longer_sizes)} to {max(longer_sizes)} rules) "
        f"{np.mean(longer_scores):.1%}, and a logistic regression {np.mean(linear_scores):.1%}."
    ) in readme
    assert f"the models with `max_rules=6` used {len(columns)} different columns" in readme
    assert "only one column appeared in all ten" in readme
    assert sum(count == 10 for count in columns.values()) == 1


@needs_repository
def test_number_of_datasets_used_to_develop():
    with (ROOT / "benchmarks" / "datasets.csv").open(newline="") as file:
        used = [row["used_to_develop"] == "yes" for row in csv.DictReader(file)]
    readme = README.read_text(encoding="utf-8")
    assert f"On {sum(used)} of the {len(used)} datasets, earlier scores guided a choice" in readme
    assert f"the counts without those {sum(used)}" in readme


def test_figure_shows_the_rule_of_the_readme():
    """The first test checks the README. This one checks the figure against the README."""
    readme = README.read_text(encoding="utf-8")
    points, column, start, end = re.search(
        r"^R1 +(\S+) +IF (.+) is high\((\d+)\.\.(\d+)\)", readme, re.M
    ).groups()
    added, value = re.search(rf"^R1 +(\S+) +=.* {column} = (\S+),", readme, re.M).groups()
    labels = re.findall(r"<!-- (.*) -->", (ROOT / "docs/figures/ramp.svg").read_text())
    assert f"IF {column} is high({start}..{end}): {points} points" in labels
    assert f"{column} {float(value):.0f}: {added} points" in labels


def test_guide_lists_every_parameter():
    section = GUIDE.read_text(encoding="utf-8").split("\n## Parameters\n")[1]
    shown = dict(re.findall(r"^\| `(\w+)` \| `(.+?)` \|", section, re.M))
    for estimator in (RampBoostClassifier, RampBoostRegressor):
        for parameter in inspect.signature(estimator).parameters.values():
            assert shown[parameter.name] == repr(parameter.default)
    assert set(shown) == set(RampBoostClassifier().get_params())


# ---- links -----------------------------------------------------------------------------------


def anchors(page):
    """The anchors that GitHub gives to the headings of a page."""
    text = BLOCK.sub("", page.read_text(encoding="utf-8"))
    headings = re.findall(r"^#+ (.+)$", text, re.M)
    return {
        re.sub(r"[^\w\- ]", "", heading).strip().lower().replace(" ", "-") for heading in headings
    }


@needs_repository
@pytest.mark.parametrize("page", PAGES + SOURCES, ids=name)
def test_links_to_this_repository(page):
    text = page.read_text(encoding="utf-8").replace("{_GUIDE}", _estimators._GUIDE)
    repository = r"(?:github|raw\.githubusercontent)\.com/LeoLaborie/rampboost/(?:blob/)?main/"
    links = [
        (ROOT / path, anchor)
        for path, anchor in re.findall(rf"https://{repository}([\w./-]+)#?([\w-]*)", text)
    ]
    if page.suffix == ".md":
        relative = re.findall(r"\]\((?!https?:|mailto:)([^)#\s]*)#?([\w-]*)\)", text)
        links += [(page.parent / path if path else page, anchor) for path, anchor in relative]
    missing = {
        f"{path.resolve().relative_to(ROOT)}#{anchor}"
        for path, anchor in links
        if not path.exists() or (anchor and anchor not in anchors(path))
    }
    assert not missing


@needs_repository
@pytest.mark.skipif(".dev" in rampboost.__version__, reason="some files are still to be added")
@pytest.mark.parametrize(
    "page", [ROOT / "CONTRIBUTING.md", ROOT / "benchmarks" / "README.md"], ids=name
)
def test_files_named_in_the_page_exist(page):
    named = re.findall(r"[\w./-]+\.(?:csv|json|py|txt)\b", page.read_text(encoding="utf-8"))
    folders = [ROOT, page.parent, page.parent / "results"]
    missing = {path for path in named if not any((folder / path).exists() for folder in folders)}
    assert named and not missing


# ---- wording ---------------------------------------------------------------------------------

# Claims that this project does not make about itself
CLAIMS = re.compile(
    r"beats? (xgboost|lightgbm|ebm)|state[- ]of[- ]the[- ]art|outperform|\bnovel\b|blazing"
    r"|lightweight|seamless|\bpowerful\b|revolutionary|well-calibrated"
    r"|\bstable rules\b|the first (package|library|method)|best (model|accuracy|in class)"
    r"|fast(er)? (model|library|package)",
    re.I,
)


def prose(path):
    """The text of a page, or the docstrings of a module."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return text
    documented = (ast.Module, ast.ClassDef, ast.FunctionDef)
    nodes = [node for node in ast.walk(ast.parse(text)) if isinstance(node, documented)]
    return "\n".join(ast.get_docstring(node) or "" for node in nodes)


@pytest.mark.parametrize("path", PAGES + SOURCES, ids=name)
def test_wording(path):
    text = prose(path)
    assert "\u2014" not in text and "\u2013" not in text  # long dashes
    if path.parent.name != "_core":  # there, "novel" is a term of the search
        assert not [match[0] for match in CLAIMS.finditer(" ".join(text.split()))]
    if ".dev" not in rampboost.__version__:
        assert not re.findall(r"\{\{[A-Z0-9_]+\}\}", text), "numbers still to be filled in"


def write_outputs():
    for page in (README, GUIDE):
        text, results = run_page(page)
        for (start, end), shown, real in reversed(results):
            if not matches(shown, real):
                text = text[:start] + real + text[end:]
        page.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/test_readme.py --write")
    write_outputs()
