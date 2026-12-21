import joblib
from sklearn.model_selection import train_test_split

from src.config.settings import load_config
from src.data.loader import load_data
from src.explain.lime_explainer import LimeExplainer
from src.explain.shap_explainer import ShapExplainer
from src.features.engineering import add_features

config = load_config()
artifact = joblib.load("models/best_model.joblib")
pipeline, cols = artifact["pipeline"], artifact["feature_cols"]
threshold = artifact["threshold"]

df = add_features(load_data(config))
X_train, X_test, y_train, y_test = train_test_split(
    df[cols],
    df[config["target"]],
    test_size=config["test_size"],
    stratify=df[config["target"]],
    random_state=config["random_seed"],
)
proba = pipeline.predict_proba(X_test)[:, 1]
X_test = X_test.assign(proba=proba)

# three sessions to explain
buyer = X_test[y_test == 1]["proba"].idxmax()  # a sure buyer
bouncer = X_test[y_test == 0]["proba"].idxmin()  # a sure non-buyer
borderline = (X_test["proba"] - threshold).abs().idxmin()  # close to the threshold
sessions = {"Likely buyer": buyer, "Likely bounce": bouncer, "Borderline": borderline}

shap_explainer = ShapExplainer(pipeline, cols)
lime_explainer = LimeExplainer(
    pipeline, cols, config["categorical_cols"], X_train, config["random_seed"]
)

for name, idx in sessions.items():
    row = X_test.loc[[idx], cols]
    score = X_test.loc[idx, "proba"]
    print(f"\n=== {name} | score {score:.2f} | really bought: {bool(y_test.loc[idx])}")

    shap_top = shap_explainer.top_reasons(row, top_n=5)
    lime_top = lime_explainer.top_reasons(row, top_n=5)

    print("SHAP:")
    for r in shap_top:
        print(
            f"  {r['feature']:<26} value={str(r['value'])[:10]:<10} "
            f"{r['shap']:+.3f}  {r['effect']}"
        )
    print("LIME:")
    for r in lime_top:
        print(f"  {r['rule']:<40} {r['weight']:+.3f}  {r['effect']}")

    shap_names = {r["feature"] for r in shap_top}
    lime_names = {r["feature"] for r in lime_top}
    print(f"Agreement: {len(shap_names & lime_names)} of 5 features appear in both")
