"""Render the README figures from the approved aggregate reports."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "assets"
TEAL = "#137B78"
BLUE = "#4869A8"
ORANGE = "#B95F36"
MUTED = "#63738A"
INK = "#16253A"


def read_report(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def chart(title, subtitle, height):
    fig, ax = plt.subplots(figsize=(8.6, height), layout="constrained")
    fig.suptitle(title, x=0.016, ha="left", fontsize=19, weight="semibold", color=INK)
    ax.set_title(subtitle, loc="left", fontsize=11, color=MUTED, pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E6ED", linewidth=0.8)
    ax.tick_params(axis="both", length=0, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig, ax


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def mae_comparison(title, subtitle, labels, values, name):
    fig, ax = chart(title, subtitle, 3.2 if len(labels) == 3 else 4.15)
    colors = [TEAL] + [BLUE if "Median" not in label else MUTED for label in labels[1:]]
    bars = ax.barh(labels, [value / 1e6 for value in values], color=colors, height=0.58)
    ax.bar_label(bars, fmt="%.2f", padding=6, color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) / 1e6 + 1.0)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("MAE (millions of original reported price units)", color=INK)
    save(fig, name)


def price_band_errors(rows):
    by_band = {row["segment"]: row for row in rows
               if row["model"] == "catboost" and row["dimension"] == "price_band"}
    bands = [
        ("(0.0, 5000000.0]", "≤5M"),
        ("(5000000.0, 10000000.0]", "5–10M"),
        ("(10000000.0, 20000000.0]", "10–20M"),
        ("(20000000.0, 30000000.0]", "20–30M"),
        ("(30000000.0, inf]", ">30M"),
    ]
    values = [by_band[key]["median_signed_error"] / 1e6 for key, _ in bands]
    labels = [
        f"{label}   ·   {by_band[key]['rows']:,} rows / {by_band[key]['groups']:,} groups"
        for key, label in bands
    ]
    fig, ax = chart("Where CatBoost over- and underpredicts",
                    "Final holdout · positive errors mean the model predicted too low", 3.95)
    bars = ax.barh(labels, values, color=[ORANGE if value < 0 else TEAL for value in values],
                   height=0.55)
    number_labels = [f"{value:+.3f}" if 0 < abs(value) < 0.01 else f"{value:+.2f}" for value in values]
    ax.bar_label(bars, labels=number_labels, padding=6, fontsize=10, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.invert_yaxis()
    ax.set_xlim(-1.9, 5.6)
    ax.set_xlabel("Median signed error (millions of original reported price units)", color=INK)
    save(fig, "holdout-price-band-errors.png")


def main():
    OUTPUT.mkdir(exist_ok=True)
    development = {row["id"]: row["pooled"]["mae"] for row in read_report("development_models.json")["models"]}
    configs = [
        ("catboost-optimized", "CatBoost · trial #11"),
        ("xgboost-optimized", "XGBoost · trial #10"),
        ("E08", "CatBoost · original"),
        ("E06", "XGBoost · original"),
        ("E02", "Geographic Median"),
        ("E01", "Global Median"),
    ]
    mae_comparison("Development model comparison", "Five group-aware folds · 34,634 out-of-fold predictions per model",
                   [label for _, label in configs], [development[key] for key, _ in configs],
                   "development-oof-mae.png")
    holdout = read_report("final_holdout.json")["holdout"]
    mae_comparison("Final holdout baseline comparison", "One evaluation · 8,932 rows across 4,342 profile groups",
                   ["CatBoost · trial #11", "Geographic Median", "Global Median"],
                   [holdout[key]["mae"] for key in ("catboost", "geographic_median", "global_median")],
                   "holdout-mae.png")
    price_band_errors(read_report("holdout_segments.json")["rows"])


if __name__ == "__main__":
    main()
