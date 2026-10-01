"""The project's check.

    ./venv/bin/python check.py

1. The file is read as documented: "NA" (no pool, no garage...) and "None" stay categories, not blanks.
2. Exactly the 5 houses over 4,000 sq ft are removed.
3. demo/model.json, the formula the browser runs, reproduces the fitted linear model on all 2,925 houses.
4. The two example houses used to test the web page (prices shown there are rounded to $500).
"""
import json

import numpy as np

from data import HERE, features, load, target
from model import SIMPLE, fit_predict


def browser_formula(m, row, hood):
    logp = m["intercept"] + sum(n["coef"] * (row[n["name"]] - n["mean"]) / n["scale"] for n in m["numeric"])
    return logp + m["neighborhoods"].get(hood, 0.0)


def main():
    full, d = load(False), load()
    assert (full["Pool QC"] == "NA").sum() == 2917 and full["Pool QC"].notna().all()
    assert (full["Mas Vnr Type"] == "None").sum() == 1752
    assert len(full) == 2930 and len(d) == 2925 and (full["Gr Liv Area"] > 4000).sum() == 5

    X, y = features(d), target(d)
    p_sklearn, _ = fit_predict("Simple linear (12 inputs)", X, y, X)
    m = json.loads((HERE / "demo" / "model.json").read_text())
    Xf = X[SIMPLE].copy()
    for n in m["numeric"]:
        Xf[n["name"]] = Xf[n["name"]].fillna(n["median"])                      # the pipeline's median imputer
    p_browser = np.array([browser_formula(m, r, h) for (_, r), h in zip(Xf.iterrows(), d["Neighborhood"])])
    assert np.abs(p_browser - p_sklearn).max() < 1e-9, np.abs(p_browser - p_sklearn).max()

    med = {n["name"]: n["median"] for n in m["numeric"]}
    house = {k: float(round(v)) for k, v in med.items()}
    house["Lot Area (log)"] = float(np.log(round(np.exp(med["Lot Area (log)"]) / 100) * 100))
    typical = np.exp(browser_formula(m, house, "NAmes"))
    better = np.exp(browser_formula(m, {**house, "Overall Qual": 9.0}, "NridgHt"))
    r = lambda x: f"${round(x / 500) * 500:,.0f}"
    scores = json.loads((HERE / "results" / "scores.json").read_text())
    assert scores["time_test_sales"] == int((d["Yr Sold"] == 2010).sum())
    print(f"OK: NA/None read as categories; 5 big houses removed; browser formula = sklearn on {len(d):,} houses; "
          f"example houses {r(typical)} and {r(better)}")


if __name__ == "__main__":
    main()
