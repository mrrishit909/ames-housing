"""Step 2: look before modelling: skewed prices, the 5 houses De Cock says to drop, and what "missing" really means.

    ./venv/bin/python eda.py   -> charts/01_price.png, 02_area.png, 03_na.png, results/eda.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import HERE, load

INK, DIM, GRID, BG, BLUE, ORANGE = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
    "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
    "axes.titlelocation": "left", "axes.titlepad": 12,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / "charts" / name, dpi=150)
    plt.close(fig)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    full, d = load(drop_outliers=False), load()
    p = d["SalePrice"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(p / 1000, bins=60, color=BLUE)
    axes[0].set_title("Sale price ($ thousands): long right tail")
    axes[1].hist(np.log(p), bins=60, color=BLUE)
    axes[1].set_title("log(price): close to symmetric")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    save(fig, "01_price.png")

    big = full["Gr Liv Area"] > 4000
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.scatter(full.loc[~big, "Gr Liv Area"], full.loc[~big, "SalePrice"] / 1000, s=6, color=BLUE, alpha=0.5, label="kept")
    ax.scatter(full.loc[big, "Gr Liv Area"], full.loc[big, "SalePrice"] / 1000, s=40, color=ORANGE, label="over 4,000 sq ft (removed, as De Cock advises)")
    for _, r in full[big].iterrows():
        left = r["Sale Condition"] == "Normal"
        ax.annotate(r["Sale Condition"], (r["Gr Liv Area"], r["SalePrice"] / 1000), textcoords="offset points",
                    xytext=(-8 if left else 6, 4), ha="right" if left else "left", color=DIM, fontsize=9)
    ax.set_xlabel("above-ground living area (sq ft)")
    ax.set_ylabel("sale price ($ thousands)")
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    ax.set_title("Price vs living area: three 'Partial' sales of huge houses don't fit the market")
    save(fig, "02_area.png")

    naive = pd.read_csv(HERE / "data" / "AmesHousing.txt", sep="\t")                 # pandas defaults
    na_naive = naive.isna().sum()
    na_real = full.isna().sum()
    cols = na_naive[na_naive > 100].sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 4.2))
    yv = np.arange(len(cols))
    ax.barh(yv + 0.2, na_naive[cols], height=0.38, color=DIM, label="pandas default: \"NA\" and \"None\" read as missing")
    ax.barh(yv - 0.2, na_real[cols], height=0.38, color=BLUE, label="reading the file as documented")
    ax.set_yticks(yv, cols)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    ax.set_title("\"Missing\" values: most are really \"none\" (no pool, no alley, no fence)")
    save(fig, "03_na.png")

    out = {"sales": len(full), "kept": len(d), "removed": full.loc[big, ["Gr Liv Area", "SalePrice", "Sale Condition"]].to_dict("records"),
           "median_price": float(p.median()), "mean_price": float(p.mean()),
           "naive_missing_cells": int(na_naive.sum()), "real_missing_cells": int(na_real.sum()),
           "pool_na": int((full["Pool QC"] == "NA").sum()), "veneer_none": int((full["Mas Vnr Type"] == "None").sum())}
    (HERE / "results" / "eda.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
