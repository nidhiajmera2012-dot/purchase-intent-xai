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
        self.feature_cols = feature_cols
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]

        # build the explainer once (it is the slow part)
        self.explainer = shap.TreeExplainer(self.model)
        self.base_value = float(np.atleast_1d(self.explainer.expected_value)[-1])

        # find which original feature each encoded column belongs to
        self.owner = []
        for name in self.prep.get_feature_names_out():
            rest = name.partition("__")[2]
            if name.startswith("cat__"):
                col = next(c for c in feature_cols if rest.startswith(c + "_"))
            else:
                col = rest
            self.owner.append(col)

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """One SHAP value per original feature for every row of X."""
        encoded = self.prep.transform(X[self.feature_cols])
        raw = self.explainer.shap_values(encoded)
        if isinstance(raw, list):  # older SHAP versions: one array per class
            raw = raw[1]
        elif raw.ndim == 3:  # newer SHAP versions: (rows, features, classes)
            raw = raw[:, :, 1]

        values = pd.DataFrame(raw, index=X.index)
        values.columns = self.owner
        return values.T.groupby(level=0).sum().T[self.feature_cols]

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
    sample = X_train.sample(1000, random_state=config["random_seed"])

    explainer = ShapExplainer(artifact["pipeline"], cols)
    values = explainer.shap_values(sample)
    importance = values.abs().mean().sort_values(ascending=False)

    # direction: for number columns, does a higher value push toward buying?
    table = pd.DataFrame({"mean_abs_shap": importance.round(4)})
    direction = {}
    for col in importance.index:
        if col in config["categorical_cols"] or sample[col].nunique() <= 2:
            direction[col] = "category / flag"
        else:
            corr = np.corrcoef(sample[col], values[col])[0, 1]
            if corr > 0:
                direction[col] = "higher = more likely"
            else:
                direction[col] = "higher = less likely"
    table["direction"] = pd.Series(direction)
    print(table.to_string())

    plt.figure(figsize=(8, 6))
    importance.sort_values().plot(kind="barh")
    plt.xlabel("Average impact on the purchase probability (mean |SHAP|)")
    plt.title(f"What drives the {artifact['model_name']} model overall")
    plt.tight_layout()
    plt.savefig("docs/shap_global.png", dpi=150)
    print("Saved docs/shap_global.png")
