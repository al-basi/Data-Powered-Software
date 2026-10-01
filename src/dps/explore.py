import pandas as pd
import numpy as np



def check_key(df, key_cols):
    n        = len(df)                              
    n_unique = len(df[key_cols].drop_duplicates())
    print(f"col {key_cols}: number of rows: {n}, number of unique keys: {n_unique}, difference: {n - n_unique}")


def profile(df):
    out= []
    for c in df.columns:
        s = df[c]
        r = {"columns": c, "dtype": str(s.dtype),
             "n_unique": s.nunique(dropna=True),
             "missing_%": round(s.isna().mean()*100, 2)}
        if pd.api.types.is_numeric_dtype(s):
            # zero_% is the share of the REPORTED hours that are zero.
            # (s == 0) is False for NaN, so without dropna() the missing hours
            # would sit in the denominator and a column of nothing but zeros
            # would read 99.9 % instead of 100 %. A fully empty column has no
            # reported hours, so its share is NaN, like its min/median/max.
            r.update({"zero_%": round((s.dropna() == 0).mean()*100, 1),
                      "min": s.min(), "median": s.median(), "max": s.max(),
                      "CV": round(s.std()/s.mean(), 3) if s.mean() else np.nan})
        out.append(r)
    return pd.DataFrame(out).set_index("columns")


def bounds_report(df, bounds):

    rows = []
    for var, (lo, hi) in bounds.items():
        cols = [c for c in df.columns if c.startswith(var + "_")]
        if not cols and var in df.columns:        
            cols = [var]
        for c in cols:
            s = pd.to_numeric(df[c], errors="coerce")
            below, above = int((s < lo).sum()), int((s > hi).sum())
            rows.append({"column": c,
                         "min": s.min(), "max": s.max(),
                         "bound_lo": lo, "bound_hi": hi,
                         "n_below": below, "n_above": above,
                         "ok": below + above == 0})
    out = pd.DataFrame(rows).set_index("column")
    return out.sort_values(["ok", "n_above", "n_below"], ascending=[True, False, False])

def outlier_report(df, cols=None, z=3.0):
    """Per column: how many values fall outside the 1.5*IQR fence and how many have |z| > z."""
    cols = cols if cols is not None else df.select_dtypes("number").columns
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.nunique() <= 1:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr    = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        zs     = (s - s.mean()).abs() / s.std()
        out    = (s < lo) | (s > hi)
        rows.append({"column": c, "min": s.min(), "max": s.max(),
                     "q1": q1, "q3": q3, "iqr": iqr,  
                     "iqr_lo": lo, "iqr_hi": hi,
                     "n_iqr": int(out.sum()), "iqr_%": round(out.mean() * 100, 2),
                     "n_z":   int((zs > z).sum()), "z_%": round((zs > z).mean() * 100, 2)})
    return pd.DataFrame(rows).set_index("column").sort_values("iqr_%", ascending=False)
