"""Draw ramp.svg: rule R1 of the README next to a hard cut-off.

    uv run --group docs python docs/figures/ramp.py

Every number in the figure is read from the model that the README fits.
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from rampboost import RampBoostClassifier

INK, GREY, BLUE = "#191919", "#666666", "#257de0"
matplotlib.rcParams["svg.hashsalt"] = "ramp"  # the same drawing gives the same file


def readme_rule():
    """The first rule of the README, and the first test row."""
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target_names[data.target]
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)
    model = RampBoostClassifier(compact=True, max_rules=6).fit(X_train, y_train)
    return model.export_rules()["rules"][0], X_test.iloc[0]


def draw(path):
    rule, row = readme_rule()
    (condition,) = rule["conditions"]
    start, end, points = condition["start"], condition["end"], rule["weight"]
    value = row[condition["feature"]]
    added = points * (value - start) / (end - start)
    middle = (start + end) / 2
    left, right = start - 170, end + 170

    figure, axes = plt.subplots(figsize=(7.4, 3.6), facecolor="white", layout="constrained")
    figure.get_layout_engine().set(w_pad=0.16, h_pad=0.16)  # a margin, for dark pages
    axes.plot([left, middle, middle, right], [0, 0, points, points], "--", color=GREY, lw=1.5)
    axes.plot(
        [left, start, end, right],
        [0, 0, points, points],
        color=BLUE,
        lw=2.2,
        solid_joinstyle="round",
    )
    axes.plot(value, added, "o", color=BLUE, ms=9, mec="white", mew=2)

    axes.annotate(
        f"{condition['feature']} {value:.0f}: {added:+.2f} points",
        (value, added),
        xytext=(12, -4),
        textcoords="offset points",
        color=INK,
        va="top",
    )
    axes.annotate(
        "a hard cut-off",
        (middle, points * 0.86),
        xytext=(-8, 0),
        textcoords="offset points",
        color=GREY,
        ha="right",
        va="center",
    )
    axes.set_title(
        f"IF {condition['feature']} is {condition['kind']}({start:.0f}..{end:.0f}): "
        f"{points:+.2f} points",
        loc="left",
        color=INK,
        fontsize=11,
    )
    axes.set_xlabel(condition["feature"], color=GREY)
    axes.set_ylabel("points added to the score", color=GREY)
    axes.set_xticks([start, middle, end], [f"{x:.0f}" for x in (start, middle, end)])
    axes.set_yticks([0, points], ["0", f"{points:+.2f}"])
    axes.set_xlim(left, right)
    axes.set_ylim(-0.25, points + 0.35)
    axes.tick_params(colors=GREY, length=3)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#cccccc")
    figure.savefig(path, metadata={"Date": None})


if __name__ == "__main__":
    draw(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("ramp.svg"))
