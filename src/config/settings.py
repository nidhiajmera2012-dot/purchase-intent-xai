import yaml
from pydantic import BaseModel

CONFIG_PATH = "src/config/config.yaml"


class Settings(BaseModel):
    """Every setting in config.yaml, with its type."""

    data_path: str
    target: str
    random_seed: int
    test_size: float
    threshold: float
    cv_folds: int
    purchase_value: float
    intervention_cost: float
    uplift: float
    best_threshold: float
    categorical_cols: list[str]
    numeric_cols: list[str]
    engineered_cols: list[str]
    log_transform_cols: list[str]
    mlflow_uri: str
    mlflow_experiment: str
    registered_model_name: str


def load_config(path: str = CONFIG_PATH) -> dict:
    """Read config.yaml and check every setting exists and has the right type."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Settings(**raw).model_dump()
