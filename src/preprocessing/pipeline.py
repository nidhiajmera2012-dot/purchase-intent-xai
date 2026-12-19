import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def build_preprocessor(config: dict) -> ColumnTransformer:
    """Build the preprocessing step (encode categories, scale numbers)."""
    cat_cols = config["categorical_cols"]
    log_cols = config["log_transform_cols"]
    all_num_cols = config["numeric_cols"] + config["engineered_cols"]
    other_num_cols = [c for c in all_num_cols if c not in log_cols]

    # skewed duration columns: log1p first, then scale
    log_pipe = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )

    # categories (including the ID columns): one-hot encode
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        [
            ("log_num", log_pipe, log_cols),
            ("num", StandardScaler(), other_num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )
