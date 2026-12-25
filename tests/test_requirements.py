from pathlib import Path

NEEDED = {
    "pandas",
    "numpy",
    "scikit-learn",
    "joblib",
    "pyyaml",
    "pydantic",
    "shap",
    "fastapi",
    "uvicorn",
}


def read_pins():
    lines = Path("requirements-api.txt").read_text().splitlines()
    return [line.strip() for line in lines if line.strip()]


def test_api_requirements_list_every_package_the_api_needs():
    names = {line.split("==")[0].lower() for line in read_pins() if "==" in line}
    assert NEEDED <= names, f"missing from requirements-api.txt: {NEEDED - names}"


def test_api_requirements_are_all_pinned():
    for line in read_pins():
        assert "==" in line, f"not pinned: {line}"
