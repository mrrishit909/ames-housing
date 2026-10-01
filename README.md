# Ames house prices: reading the data right, then modelling it

Predict what a house in Ames, Iowa sold for (2006–2010) from its features, starting with the exploratory work that
decides whether the model can be trusted. Includes a [browser price estimator](https://mrrishit909.github.io/projects/ames-housing/demo/).

Build log: https://mrrishit909.github.io/projects/ames-housing/

## Data

Dean De Cock, "Ames, Iowa: Alternative to the Boston Housing Data Set", *Journal of Statistics Education* (2011):
2,930 residential sales from the Ames Assessor's Office, 82 columns
(https://jse.amstat.org/v19n3/decock/AmesHousing.txt, downloaded by `data.py`). Kaggle's "House Prices" competition
uses a 1,460-house subset of this file.

## Steps

| Step | File | What it does |
|---|---|---|
| 1 | `data.py` | reads the file as documented; drops the 5 houses over 4,000 sq ft (De Cock's advice); builds features |
| 2 | `eda.py` → `charts/` | price skew, the 5 unusual sales, and what "missing" really means |
| 3 | `model.py` → `results/` | four models; 10-fold cross-validation and a time test (learn on 2006–09, predict 2010) |
| 4 | `demo/`, `check.py` | browser estimator from the 12-input linear model; checks that the browser formula equals the model |

## What the exploration caught

- **"NA" means "none" here.** The documentation says `NA` = No Pool / No Garage / No Basement, and `None` is a masonry
  veneer type. pandas' default reader turns both into blanks: **15,749 "missing" cells, of which only 719 are really
  unknown** (mostly lot frontage, and garage year for houses with no garage). Reading the file as documented
  (`keep_default_na=False`) keeps them as information.
- **Five sales don't belong.** Houses over 4,000 sq ft: three are partial sales of huge new houses at $160–185k, not market
  prices. De Cock recommends removing all five; left in, they'd drag the price-per-square-foot line down.
- **Prices are skewed** (median $160,000, mean $180,412), so models predict log price; errors then read as percentages.

## Results

| Model | Typical error (CV) | Within 10% (CV) | Typical error, 2010 sales |
|---|---:|---:|---:|
| Neighbourhood median | 14.3% | 38% | 15.0% |
| Linear, 12 inputs a buyer knows | 7.1% | 65% | 7.2% |
| Ridge, all features | 6.3% | 71% | 6.5% |
| **Gradient boosting, all features** | **5.7%** | **72%** | **5.9%** |

"Typical error" is the median absolute percentage error.

- Models trained on 2006–09 predicted 2010 nearly as well as cross-validation suggested, so the 2008 crash didn't break
  them in this market.
- What moves price most (gradient boosting, permutation importance on 2010 sales): total square footage, overall
  quality, then neighbourhood.
- The 12-input linear model gets within a point and a half of the best model and fits in a web page, so it powers the
  estimator. Its 80% range comes from its own cross-validated errors.

## Check

`check.py` confirms the file is read as documented and exactly 5 houses are removed. It also confirms the formula the
web page runs reproduces the fitted model on all 2,925 houses (to 1e-9 in log price), and computes the two example
houses used to test the page ($168,500 and $222,500).

## Run it

```
python3 -m venv venv && ./venv/bin/pip install pandas scikit-learn matplotlib
./venv/bin/python eda.py && ./venv/bin/python model.py && ./venv/bin/python check.py
```

## Not done

- No stacking or tuning sweep; the point is the workflow, not the last 0.1%.
- One town, 2006–2010 dollars: not an appraisal tool for anywhere else.
