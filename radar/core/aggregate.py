"""Mean ± std over seeds (D8, D16)."""
import pandas as pd


def mean_std(frames: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Group the per-seed frames by `keys`; every other numeric column c becomes c (mean) and c_std (ddof=0).
    Groups keep the first frame's row order, so tables read in the same order as a single run."""
    df = pd.concat(frames, ignore_index=True)
    values = [c for c in frames[0].columns if c not in keys and pd.api.types.is_numeric_dtype(frames[0][c])]
    g = df.groupby(keys, sort=False)[values]
    mean, std = g.mean(), g.std(ddof=0)
    out = mean.copy()
    for c in values:
        out.insert(out.columns.get_loc(c) + 1, f"{c}_std", std[c])
    return out.reset_index()
