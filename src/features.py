"""Feature engineering and preprocessing (owned by Member A).

Public interface (stable):
    build_features(df) -> df
    get_preprocessor(kind) -> sklearn ColumnTransformer, kind in {"linear", "tree"}

The preprocessor must always be wrapped in a Pipeline together with the model,
so that imputers, scalers and encoders are fitted on the training data only.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from .config import AUDIO, BINARY, CATEGORICAL, LOG_COLS, NUMERIC

ENGINEERED = ["n_genres", "n_artists", "energy_acoustic_diff", "vibe_score"]


def build_features(df):
    """Add stateless engineered features (decision D12) and return a new DataFrame.

    Requires the columns produced by notebook 01: `artists`, `energy`,
    `acousticness`, `valence`, `danceability`, `explicit`, `n_genres`.
    Nothing is learned from the data here, so it is safe to apply to any split.
    """
    out = df.copy()
    out["n_artists"] = out["artists"].str.count(";") + 1
    out["energy_acoustic_diff"] = out["energy"] - out["acousticness"]
    out["vibe_score"] = (out["valence"] + out["danceability"] + out["energy"]) / 3
    out["explicit"] = out["explicit"].astype(int)
    out["mode"] = out["mode"].astype(int)
    return out


def _numeric_pipeline(log, scale):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", RobustScaler()))
    return Pipeline(steps)


def get_preprocessor(kind, drop_cols=()):
    """Return a ColumnTransformer.

    kind = "linear": median imputation, log1p on skewed columns, RobustScaler,
                     one-hot for categoricals (LogReg, KNN).
    kind = "tree"  : median imputation on raw values, one-hot for categoricals.
    drop_cols      : optional columns to leave out (used for the feature ablation).
    """
    if kind not in ("linear", "tree"):
        raise ValueError("kind must be 'linear' or 'tree'")
    drop = set(drop_cols)
    linear = kind == "linear"

    log_cols = [c for c in LOG_COLS if c not in drop] if linear else []
    num_cols = [c for c in NUMERIC if c not in drop and c not in log_cols]
    bin_cols = [c for c in BINARY if c not in drop]
    cat_cols = [c for c in CATEGORICAL if c not in drop and c != "time_signature"]
    ts_cols = [c for c in ["time_signature"] if c not in drop]

    onehot = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    parts = []
    if log_cols:
        parts.append(("log", _numeric_pipeline(log=True, scale=True), log_cols))
    if num_cols:
        parts.append(("num", _numeric_pipeline(log=False, scale=linear), num_cols))
    if bin_cols:
        parts.append(("bin", "passthrough", bin_cols))
    if ts_cols:  # 0 was set to NaN in notebook 01, so impute before one-hot
        parts.append(("ts", Pipeline([("impute", SimpleImputer(strategy="median")),
                                      ("onehot", onehot())]), ts_cols))
    if cat_cols:
        parts.append(("cat", onehot(), cat_cols))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)
