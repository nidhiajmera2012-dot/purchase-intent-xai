import pytest

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.trainer import MODEL_NAMES, ModelTrainer


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_returns_probabilities(name):
    config = load_config()
    df = add_features(load_data(config)).sample(1000, random_state=0)
    cols = (
        config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
    )
    X, y = df[cols], df[config["target"]]

    trainer = ModelTrainer(name, config).fit(X, y)
    proba = trainer.predict_proba(X)

    assert len(proba) == len(X)
    assert proba.min() >= 0 and proba.max() <= 1


def test_unknown_model_name_raises_error():
    config = load_config()
    with pytest.raises(ValueError):
        ModelTrainer("Not A Model", config)
