import pytest
import yaml
from pydantic import ValidationError

from src.config.settings import load_config


def test_config_loads_with_correct_types():
    config = load_config()
    assert isinstance(config["random_seed"], int)
    assert isinstance(config["categorical_cols"], list)
    assert 0 < config["best_threshold"] < 1


def test_missing_setting_gives_clear_error(tmp_path):
    config = load_config()
    del config["target"]
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValidationError):
        load_config(str(bad_file))


def test_wrong_type_gives_clear_error(tmp_path):
    config = load_config()
    config["cv_folds"] = "five"
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValidationError):
        load_config(str(bad_file))
