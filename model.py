"""Step 3: how well can sale prices be predicted, and does it hold up on a later year?

    ./venv/bin/python model.py

Models (all predict log price):
    Neighbourhood median   what an agent might quote from the street name alone
    Simple linear (12)     12 inputs a buyer would know; this one powers the browser estimator (demo/)
    Ridge (all)            every feature, regularised
    Gradient boosting      every feature, non-linear
Tests: 10-fold cross-validation on 2006-2010, and a time test: learn on 2006-2009, predict the 339 sales of 2010.
results/scores.json, results/importance.csv, demo/model.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import HERE, features, load, target

SIMPLE = ["Overall Qual", "Gr Liv Area", "Total Bsmt SF", "Garage Cars", "Year Built", "Year Remod/Add", "Full Bath",
          "Kitchen Qual", "Fireplaces", "Lot Area (log)", "Central Air", "Neighborhood"]


class NeighbourhoodMedian:
    def fit(self, X, y):
        self.med = pd.Series(y).groupby(X["Neighborhood"].astype(str).values).median()
        self.all = float(np.median(y))
        return self

    def predict(self, X):
        return X["Neighborhood"].astype(str).map(self.med).fillna(self.all).values


def linear(cols):
    num = [c for c in cols if c != "Neighborhood"]
    prep = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                              ("hood", OneHotEncoder(handle_unknown="ignore"), ["Neighborhood"])])
    return make_pipeline(prep, LinearRegression() if len(cols) <= 12 else RidgeCV(alphas=np.logspace(-2, 3, 30)))


MODELS = {
    "Neighbourhood median": lambda cols: NeighbourhoodMedian(),
    "Simple linear (12 inputs)": lambda cols: linear(SIMPLE),
    "Ridge (all features)": lambda cols: linear(cols),
    "Gradient boosting (all features)": lambda cols: HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.04, max_leaf_nodes=15, categorical_features="from_dtype", random_state=0),
}


def score(y, p, prices):
    err = np.exp(p) - prices
    return {"rmse_log": float(np.sqrt(np.mean((p - y) ** 2))), "mae_usd": float(np.mean(np.abs(err))),
            "median_abs_pct": float(np.median(np.abs(err) / prices)),
            "within_10pct": float(np.mean(np.abs(err) / prices <= 0.10))}


def fit_predict(name, Xa, ya, Xb):
    cols = list(Xa.columns)
    m = MODELS[name](cols)
    cols_used = SIMPLE if name.startswith("Simple") else cols
    m.fit(Xa[cols_used], ya)
    return m.predict(Xb[cols_used]), m


def main():
    d = load()
    X, y, prices = features(d), target(d), d["SalePrice"].values
    out = {"sales": len(d), "removed_over_4000_sqft": int((load(False)["Gr Liv Area"] > 4000).sum()), "cv": {}, "time_test": {}}

    for name in MODELS:
        pred = np.zeros(len(y))
        for tr, te in KFold(10, shuffle=True, random_state=0).split(X):
            pred[te] = fit_predict(name, X.iloc[tr], y[tr], X.iloc[te])[0]
        out["cv"][name] = score(y, pred, prices)

    early, late = (d["Yr Sold"] < 2010).values, (d["Yr Sold"] == 2010).values
    for name in MODELS:
        p = fit_predict(name, X[early], y[early], X[late])[0]
        out["time_test"][name] = score(y[late], p, prices[late])
    out["time_test_sales"] = int(late.sum())

    # what drives price in the best model: shuffle one feature at a time on the 2010 sales
    _, gb = fit_predict("Gradient boosting (all features)", X[early], y[early], X[late])
    imp = permutation_importance(gb, X[late], y[late], n_repeats=10, random_state=0, scoring="neg_root_mean_squared_error")
    pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).round(4).rename("rmse_increase").to_csv(HERE / "results" / "importance.csv")

    # the browser estimator: simple linear model on all sales, with a range from its cross-validated errors
    _, lin = fit_predict("Simple linear (12 inputs)", X, y, X)
    pre, reg = lin[0], lin[-1]
    num = [c for c in SIMPLE if c != "Neighborhood"]
    imputer, scaler = pre.named_transformers_["num"][0], pre.named_transformers_["num"][1]
    hoods = list(pre.named_transformers_["hood"].categories_[0])
    coef = reg.coef_
    cv_resid = []
    for tr, te in KFold(10, shuffle=True, random_state=0).split(X):
        cv_resid += list(y[te] - fit_predict("Simple linear (12 inputs)", X.iloc[tr], y[tr], X.iloc[te])[0])
    demo = {
        "intercept": float(reg.intercept_),
        "numeric": [{"name": c, "mean": float(m), "scale": float(s), "coef": float(b), "median": float(med),
                     "min": float(X[c].min()), "max": float(X[c].max())}
                    for c, m, s, b, med in zip(num, scaler.mean_, scaler.scale_, coef[:len(num)], imputer.statistics_)],
        "neighborhoods": {h: float(b) for h, b in zip(hoods, coef[len(num):])},
        "range_log": [float(np.quantile(cv_resid, 0.1)), float(np.quantile(cv_resid, 0.9))],
        "cv_median_abs_pct": out["cv"]["Simple linear (12 inputs)"]["median_abs_pct"],
    }
    (HERE / "demo").mkdir(exist_ok=True)
    (HERE / "demo" / "model.json").write_text(json.dumps(demo, indent=1) + "\n")
    (HERE / "results" / "scores.json").write_text(json.dumps(out, indent=2) + "\n")
    for part in ["cv", "time_test"]:
        print(part)
        for k, v in out[part].items():
            print(f"  {k:34} typical error {v['median_abs_pct']:.1%}  within 10%: {v['within_10pct']:.0%}  MAE ${v['mae_usd']:,.0f}  RMSE(log) {v['rmse_log']:.3f}")


if __name__ == "__main__":
    main()
