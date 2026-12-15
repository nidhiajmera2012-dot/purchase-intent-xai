from pathlib import Path

import pandas as pd
import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(path: str = "src/config/config.yaml") -> dict:
    """Read the YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(config: dict) -> pd.DataFrame:
    """Load the CSV and check that the expected columns exist."""
    csv_path = Path(config["data_path"])

    if not csv_path.exists():
        logger.error("Data file not found: %s", csv_path)
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    expected = (
        config["categorical_cols"] + config["numeric_cols"] + [config["target"]]
    )
    missing = [c for c in expected if c not in df.columns]
    if missing:
        logger.error("Missing columns: %s", missing)
        raise ValueError(f"Missing columns: {missing}")

    logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])
    return df