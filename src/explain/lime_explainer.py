import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


class LimeExplainer:
    """LIME explanations for single sessions (a second, independent view)."""

    def __init__(self, pipeline, feature_cols, categorical_cols, train_X, seed=42):
        self.pipeline = pipeline
        self.feature_cols = feature_cols
        self.cat_cols = [c for c in feature_cols if c in categorical_cols]

        # LIME needs numbers, so every category gets a code (0, 1, 2, ...)
        self.categories = {c: sorted(train_X[c].unique()) for c in self.cat_cols}
        cat_index = [feature_cols.index(c) for c in self.cat_cols]
        cat_names = {
            feature_cols.index(c): [str(v) for v in self.categories[c]]
            for c in self.cat_cols
        }

        self.explainer = LimeTabularExplainer(
            self.encode(train_X),
            feature_names=feature_cols,
            categorical_features=cat_index,
            categorical_names=cat_names,
            class_names=["no purchase", "purchase"],
            mode="classification",
            random_state=seed,
        )

    def encode(self, X: pd.DataFrame):
        """Turn a table into numbers (categories become codes)."""
        out = X[self.feature_cols].copy()
        for col in self.cat_cols:
            codes = {value: i for i, value in enumerate(self.categories[col])}
            out[col] = out[col].map(codes)
        return out.to_numpy(dtype=float)

    def decode(self, array) -> pd.DataFrame:
        """Turn numbers back into a table the model understands."""
        data = pd.DataFrame(array, columns=self.feature_cols)
        for col in self.cat_cols:
            values = self.categories[col]
            data[col] = [values[round(code)] for code in data[col]]
        return data

    def predict_fn(self, array):
        """LIME calls this many times with slightly changed copies of the session."""
        return self.pipeline.predict_proba(self.decode(array))

    def top_reasons(self, X: pd.DataFrame, top_n: int = 5, num_samples: int = 2000):
        """The features that mattered most for ONE session (X has one row)."""
        explanation = self.explainer.explain_instance(
            self.encode(X)[0],
            self.predict_fn,
            num_features=top_n,
            num_samples=num_samples,
            labels=(1,),
        )
        weights = explanation.as_map()[1]
        rules = explanation.as_list(label=1)
        return [
            {
                "feature": self.feature_cols[index],
                "rule": rule,
                "weight": float(weight),
                "effect": "toward buying" if weight > 0 else "away from buying",
            }
            for (index, weight), (rule, _) in zip(weights, rules)
        ]
