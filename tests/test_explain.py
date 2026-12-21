import joblib
import numpy as np

from src.config.settings import load_config
from src.data.loader import load_data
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
