import pandas as pd
import pytest

from src.data.loader import load_config, load_data


def test_loader_reads_data():
    config = load_config()
    df = load_data(config)
    assert len(df) == 12000
    assert config["target"] in df.columns


def test_loader_fails_on_missing_file():
    config = load_config()
    config["data_path"] = "does/not/exist.csv"
    with pytest.raises(FileNotFoundError):
        load_data(config)


def test_loader_fails_on_missing_columns(tmp_path):
    config = load_config()
    df = pd.read_csv(config["data_path"]).drop(columns=["Browser"])
    bad_csv = tmp_path / "bad.csv"
    df.to_csv(bad_csv, index=False)
    config["data_path"] = str(bad_csv)
    with pytest.raises(ValueError):
        load_data(config)
