"""Shared loading and features for the Ames housing data (Dean De Cock, 2011; 2,930 sales, Ames, Iowa, 2006-2010).

Two traps handled here:
- In this file "NA" means "none" (NA = No Pool, No Garage, No Basement...) and "None" is a real veneer type.
  pandas' default reader turns both into missing values, so the file is read with keep_default_na=False.
- De Cock recommends removing houses over 4,000 sq ft: 3 partial sales that aren't market prices + 2 huge houses.
"""
import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
QUALITY = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "NA": 0}


def load(drop_outliers=True):
    path = HERE / "data" / "AmesHousing.txt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        ctx = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
        path.write_bytes(urllib.request.urlopen(URL, context=ctx, timeout=60).read())
    d = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""])
    if drop_outliers:
        d = d[d["Gr Liv Area"] <= 4000]
    return d.reset_index(drop=True)


def features(d):
    """Numeric features + neighbourhood; NaN left where the value is genuinely unknown (lot frontage, a few cells)."""
    f = pd.DataFrame(index=d.index)
    for col in ["Overall Qual", "Overall Cond", "Gr Liv Area", "Total Bsmt SF", "Garage Cars", "Garage Area",
                "Full Bath", "Half Bath", "Bsmt Full Bath", "TotRms AbvGrd", "Fireplaces", "Lot Frontage",
                "Mas Vnr Area", "Wood Deck SF", "Open Porch SF", "Year Built", "Year Remod/Add"]:
        f[col] = pd.to_numeric(d[col], errors="coerce")
    for col in ["Exter Qual", "Kitchen Qual", "Bsmt Qual", "Heating QC", "Fireplace Qu", "Garage Qual", "Pool QC"]:
        f[col] = d[col].map(QUALITY)
    f["Lot Area (log)"] = np.log(d["Lot Area"])
    f["Total SF"] = f["Gr Liv Area"] + f["Total Bsmt SF"].fillna(0)
    f["Age at sale"] = d["Yr Sold"] - d["Year Built"]
    f["Years since remodel"] = d["Yr Sold"] - d["Year Remod/Add"]
    f["Central Air"] = (d["Central Air"] == "Y").astype(int)
    f["Neighborhood"] = d["Neighborhood"].astype("category")
    return f


def target(d):
    return np.log(d["SalePrice"].values)     # prices are skewed; errors in logs are roughly percentage errors
