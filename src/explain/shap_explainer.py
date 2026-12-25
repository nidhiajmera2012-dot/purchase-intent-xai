from pathlib import Path

import joblib
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    config = load_config()
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from src.config.settings import load_config
from src.data.loader import load_data
from src.features.engineering import add_features


class ShapExplainer:
    """SHAP values for the final model, added up per ORIGINAL feature."""

    def __init__(self, pipeline, feature_cols):
        self.feature_cols = list(feature_cols)
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]

        # build the explainer once (it is the slow part)
        self.explainer = shap.TreeExplainer(self.model)
        expected = np.atleast_1d(self.explainer.expected_value)
        self.base_value = float(expected[-1])

        # map each output column of self.prep back to its original input feature
        self.owner = self._resolve_feature_owners()

    def _resolve_feature_owners(self) -> list[str]:
        owners: list[str] = []
        transformers = getattr(self.prep, "transformers_", None)

        if transformers:
            for _, transformer, cols in transformers:
                if transformer == "drop":
                    continue
                if isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
                    col_list = list(cols)
                else:
                    col_list = [cols]

                if hasattr(transformer, "get_feature_names_out"):
                    try:
                        out_names = transformer.get_feature_names_out(col_list)
                    except TypeError:
                        out_names = transformer.get_feature_names_out()
                    if len(col_list) == 1:
                        owners.extend([col_list[0]] * len(out_names))
                        continue
                    for out_name in out_names:
                        matched = next(
                            (
                                c
                                for c in col_list
                                if out_name.startswith(f"{c}_") or out_name == c
                            ),
                            col_list[0],
                        )
                        owners.append(matched)
                else:
                    owners.extend(col_list)

        if len(owners) == len(self.prep.get_feature_names_out()):
            return owners

        # fallback if transformer metadata does not match output width
        fallback: list[str] = []
        for name in self.prep.get_feature_names_out():
            rest = name.partition("__")[2] or name
            if name.startswith("cat__"):
                col = next(
                    (c for c in self.feature_cols if rest.startswith(c + "_")), rest
                )
            else:
                col = rest
            fallback.append(col)
        return fallback

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """One SHAP value per original feature for every row of X."""
        encoded = self.prep.transform(X[self.feature_cols])
        raw = self.explainer.shap_values(encoded)

        if isinstance(raw, list):
            raw = raw[1] if len(raw) > 1 else raw[0]
        elif isinstance(raw, np.ndarray) and raw.ndim == 3:
            raw = raw[:, :, 1] if raw.shape[2] > 1 else raw[:, :, 0]

        raw_arr = np.asarray(raw)
        if raw_arr.ndim == 1:
            raw_arr = raw_arr.reshape(1, -1)

        values = pd.DataFrame(
            raw_arr, index=X.index, columns=self.owner[: raw_arr.shape[1]]
        )
        grouped = values.T.groupby(level=0).sum().T
        present_cols = [c for c in self.feature_cols if c in grouped.columns]
        return grouped[present_cols]

    def top_reasons(self, X: pd.DataFrame, top_n: int = 5) -> list:
        """The features that moved the score of ONE session (X has one row) the most."""
        values = self.shap_values(X).iloc[0]
        order = values.abs().sort_values(ascending=False).index[:top_n]
        return [
            {
                "feature": col,
                "value": X.iloc[0][col],
                "shap": float(values[col]),
                "effect": "toward buying" if values[col] > 0 else "away from buying",
            }
            for col in order
        ]

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Average size of the SHAP value for each feature (bigger = matters more)."""
        return self.shap_values(X).abs().mean().sort_values(ascending=False)


if __name__ == "__main__":
    config = load_config()
    artifact = joblib.load("models/best_model.joblib")
    cols = artifact["feature_cols"]

    # use a sample of the TRAINING data to describe how the model behaves
    df = add_features(load_data(config))
    X_train, _, _, _ = train_test_split(
        df[cols],
        df[config["target"]],
        test_size=config["test_size"],
        stratify=df[config["target"]],
        random_state=config["random_seed"],
    )
    sample_size = min(1000, len(X_train))
    sample = X_train.sample(sample_size, random_state=config["random_seed"])

    explainer = ShapExplainer(artifact["pipeline"], cols)
    values = explainer.shap_values(sample)
    importance = values.abs().mean().sort_values(ascending=False)

    # direction: for number columns, does a higher value push toward buying?
    categorical_cols = set(config.get("categorical_cols", []))
    table = pd.DataFrame({"mean_abs_shap": importance.round(4)})
    direction = {}
    for col in importance.index:
        if col in categorical_cols or sample[col].nunique() <= 2:
            direction[col] = "category / flag"
        else:
            corr = np.corrcoef(sample[col], values[col])[0, 1]
            if np.isnan(corr):
                direction[col] = "no variance"
            elif corr > 0:
                direction[col] = "higher = more likely"
            else:
                direction[col] = "higher = less likely"
    table["direction"] = pd.Series(direction)
    print(table.to_string())

    output_dir = Path("docs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "shap_global.png"

    plt.figure(figsize=(8, 6))
    importance.sort_values().plot(kind="barh")
    plt.xlabel("Average impact on the purchase probability (mean |SHAP|)")
    plt.title(f"What drives the {artifact['model_name']} model overall")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved {output_path}")
