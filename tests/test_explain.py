import joblib
import numpy as np

from src.config.settings import load_config
from src.data.loader import load_data
from src.explain.lime_explainer import LimeExplainer
from src.explain.shap_explainer import ShapExplainer
from src.features.engineering import add_features


def load_parts():
    config = load_config()
    artifact = joblib.load("models/best_model.joblib")
    cols = artifact["feature_cols"]
    X = add_features(load_data(config))[cols].head(50)
    return artifact["pipeline"], cols, X


def test_shap_values_have_one_column_per_original_feature():
    pipeline, cols, X = load_parts()
    values = ShapExplainer(pipeline, cols).shap_values(X)
    assert list(values.columns) == cols
    assert len(values) == len(X)


def test_shap_values_add_up_to_the_prediction():
    pipeline, cols, X = load_parts()
    explainer = ShapExplainer(pipeline, cols)
    total = explainer.shap_values(X).sum(axis=1) + explainer.base_value
    proba = pipeline.predict_proba(X)[:, 1]
    assert np.allclose(total, proba, atol=1e-6)


def test_shap_top_reasons_are_sorted_and_limited():
    pipeline, cols, X = load_parts()
    reasons = ShapExplainer(pipeline, cols).top_reasons(X.head(1), top_n=3)
    assert len(reasons) == 3
    sizes = [abs(r["shap"]) for r in reasons]
    assert sizes == sorted(sizes, reverse=True)
    for r in reasons:
        assert (r["shap"] > 0) == (r["effect"] == "toward buying")


def test_lime_returns_requested_number_of_features():
    config = load_config()
    pipeline, cols, X = load_parts()
    train_X = add_features(load_data(config))[cols].head(500)
    lime_explainer = LimeExplainer(pipeline, cols, config["categorical_cols"], train_X)
    reasons = lime_explainer.top_reasons(X.head(1), top_n=4, num_samples=300)
    assert len(reasons) == 4
    assert all(r["feature"] in cols for r in reasons)
