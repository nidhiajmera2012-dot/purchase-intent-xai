import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.threshold import best_threshold, profit_curve
from src.models.trainer import ModelTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_NAME = "Random Forest"  # the model you want a threshold for
USE_PAGE_VALUES = False  # True = with PageValues, False = without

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

# 1. honest probabilities for every training row (out-of-fold)
cv = StratifiedKFold(
    n_splits=config["cv_folds"], shuffle=True, random_state=config["random_seed"]
)
oof = np.zeros(len(y_train))
for train_idx, val_idx in cv.split(X_train, y_train):
    y_tr = y_train.iloc[train_idx]
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    trainer = ModelTrainer(MODEL_NAME, config, spw)
    trainer.fit(X_train.iloc[train_idx], y_tr)
    oof[val_idx] = trainer.predict_proba(X_train.iloc[val_idx])

# 2. profit for many thresholds
curve = profit_curve(
    y_train,
    oof,
    config["purchase_value"],
    config["intervention_cost"],
    config["uplift"],
)
best = best_threshold(curve)

# 3. compare with simple alternatives
at_half = curve[curve["threshold"] == 0.5].iloc[0]
buyers = int((y_train == 1).sum())
everyone = (
    buyers * config["uplift"] * config["purchase_value"]
    - len(y_train) * config["intervention_cost"]
)

print(f"Model: {MODEL_NAME} | PageValues: {USE_PAGE_VALUES}")
print(f"Purchase value {config['purchase_value']}, cost {config['intervention_cost']}")
print(f"\nBest threshold: {best['threshold']}")
print(f"  flagged {int(best['flagged'])} sessions, caught {int(best['caught'])} buyers")
print(f"  precision {best['precision']:.3f}, recall {best['recall']:.3f}")
print(f"  profit {best['profit']:,.0f}")
print(f"\nProfit at 0.5:        {at_half['profit']:,.0f}")
print(f"Flag everyone:        {everyone:,.0f}")
print("Flag nobody:          0")

# 4. chart
plt.figure(figsize=(8, 4))
plt.plot(curve["threshold"], curve["profit"])
plt.axvline(best["threshold"], color="red", linestyle="--", label="best threshold")
plt.axvline(0.5, color="grey", linestyle=":", label="0.5")
plt.xlabel("Threshold")
plt.ylabel("Expected profit")
plt.title(f"Profit vs threshold ({MODEL_NAME})")
plt.legend()
plt.tight_layout()
plt.savefig("docs/profit_curve.png")
logger.info("Saved chart to docs/profit_curve.png")
