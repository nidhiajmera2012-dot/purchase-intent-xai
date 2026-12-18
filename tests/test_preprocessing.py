import numpy as np

from src.data.loader import load_config, load_data
from src.preprocessing.pipeline import build_preprocessor


def get_features(config):
    df = load_data(config)
    return df[config["categorical_cols"] + config["numeric_cols"]]


def test_preprocessor_output_has_no_missing_values():
    config = load_config()
    X = get_features(config)
    out = build_preprocessor(config).fit_transform(X)
    assert out.shape[0] == len(X)
    assert not np.isnan(out).any()


def test_preprocessor_handles_unseen_category():
    config = load_config()
    X = get_features(config)
    preprocessor = build_preprocessor(config).fit(X)

    new_row = X.iloc[[0]].copy()
    new_row["Browser"] = 999  # a browser ID never seen in training
    result = preprocessor.transform(new_row)
    assert result.shape[0] == 1
