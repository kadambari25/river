from __future__ import annotations

import csv
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = pathlib.Path(__file__).parent / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"Average rating": "#b4b4b4", "Baseline": "#257de0", "BiasedMF": "#f47230"}
SPLITS = {"random": "Random split", "chronological": "Chronological split"}
ROWS = (
    ("known", "random", "Random: known user and film"),
    ("known", "chronological", "Chronological: known user and film"),
    ("new", "chronological", "Chronological: new user or film"),
    ("all", "random", "Random: all cases"),
    ("all", "chronological", "Chronological: all cases"),
)


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / f"{name}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def clean(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0, colors=INK)
    ax.set_axisbelow(True)


def plot_errors() -> None:
    scores = [row for row in read("scores") if row["scope"] == "known"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, (model, color) in enumerate(COLORS.items()):
        for j, name in enumerate(SPLITS):
            values = [float(r["mae"]) for r in scores if r["split"] == name and r["model"] == model]
            height = statistics.fmean(values)
            x = j + (i - 1) * 0.27
            ax.bar(x, height, width=0.25, color=color, label=model if j == 0 else None)
            ax.text(x, height + 0.015, f"{height:.3f}", ha="center", color=INK, fontsize=9)
    cases = {r["split"]: int(r["cases"]) for r in scores}
    ax.set_xticks(
        range(len(SPLITS)), [f"{label}\n(n = {cases[k]:,})" for k, label in SPLITS.items()]
    )
    ax.set_ylabel("MAE in stars (lower is better)", color=INK)
    ax.set_ylim(0, 1.15)
    clean(ax)
    ax.legend(ncols=3, frameon=False, loc="upper center", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure1_mae.png", dpi=200)


def plot_advantage() -> None:
    found = {(r["scope"], r["split"]): r for r in read("comparison")}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axvline(0, color=MUTED, linewidth=1)
    for y, (scope, name, _) in enumerate(ROWS):
        row = found[scope, name]
        low, value, high = (float(row[key]) for key in ("ci_low", "advantage", "ci_high"))
        ax.plot([low, high], [y, y], color=COLORS["Baseline"], linewidth=2)
        ax.plot(value, y, "o", color=COLORS["Baseline"], markersize=8)
        ax.text(0.0365, y, f"{value:+.4f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(
        range(len(ROWS)),
        [f"{label}\n(n = {int(found[s, n]['cases']):,})" for s, n, label in ROWS],
        fontsize=9,
    )
    ax.set_xlim(-0.012, 0.042)
    ax.set_ylim(len(ROWS) - 0.4, -0.5)
    ax.set_xticks([-0.01, 0, 0.01, 0.02, 0.03])
    ax.set_xlabel("MAE advantage of BiasedMF in stars (above 0 is better)", color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    clean(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure2_advantage.png", dpi=200)


if __name__ == "__main__":
    plot_errors()
    plot_advantage()
