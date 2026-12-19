import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.trainer import ModelTrainer

USE_PAGE_VALUES = True  # change to False to see the other features more clearly

config = load_config()
if not USE_PAGE_VALUES:
    config["numeric_cols"] = [c for c in config["numeric_cols"] if c != "PageValues"]

df = add_features(load_data(config))
cols = config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
X_train, _, y_train, _ = train_test_split(
    df[cols],
    df[config["target"]],
    test_size=config["test_size"],
    stratify=df[config["target"]],
    random_state=config["random_seed"],
)

# split the training data once more: fit on 75%, measure importance on 25%
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    stratify=y_train,
    random_state=config["random_seed"],
)
trainer = ModelTrainer("LightGBM", config).fit(X_fit, y_fit)

# Method 1: importance built into the model (added up per original column)
names = trainer.pipeline.named_steps["prep"].get_feature_names_out()
values = trainer.pipeline.named_steps["model"].feature_importances_
model_imp = pd.Series(0.0, index=cols)
for name, value in zip(names, values):
    for col in cols:
        if name.endswith("__" + col) or name.startswith("cat__" + col + "_"):
            model_imp[col] += value
            break
model_imp = 100 * model_imp / model_imp.sum()

# Method 2: permutation importance (shuffle one column, see how much PR-AUC drops)
perm = permutation_importance(
    trainer.pipeline,
    X_val,
    y_val,
    scoring="average_precision",
    n_repeats=5,
    random_state=config["random_seed"],
)
perm_imp = pd.Series(perm.importances_mean, index=cols)

table = pd.DataFrame(
    {"model_importance_%": model_imp.round(1), "permutation_drop": perm_imp.round(4)}
)
table["model_rank"] = table["model_importance_%"].rank(ascending=False).astype(int)
table["perm_rank"] = table["permutation_drop"].rank(ascending=False).astype(int)
print(table.sort_values("permutation_drop", ascending=False).to_string())
