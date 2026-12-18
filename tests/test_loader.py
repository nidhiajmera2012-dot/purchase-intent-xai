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
