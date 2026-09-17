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
            r.update({"zero_%": round((s == 0).mean()*100, 1),
                      "min": s.min(), "median": s.median(), "max": s.max(),
                      "CV": round(s.std()/s.mean(), 3) if s.mean() else np.nan})
        out.append(r)
    return pd.DataFrame(out).set_index("columns")