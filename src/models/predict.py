import joblib
import pandas as pd

from src.features.engineering import add_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

artifact = joblib.load("models/best_model.joblib")
pipeline = artifact["pipeline"]
feature_cols = artifact["feature_cols"]
threshold = artifact["threshold"]


def predict_session(session: dict) -> float:
    """Return the purchase probability for one session."""
    row = add_features(pd.DataFrame([session]))[feature_cols]
    return float(pipeline.predict_proba(row)[0, 1])


if __name__ == "__main__":
    session = {
        "Administrative": 2,
        "Administrative_Duration": 60.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 40,
        "ProductRelated_Duration": 1500.0,
        "BounceRates": 0.01,
        "ExitRates": 0.02,
        "PageValues": 25.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }
    probability = predict_session(session)
    decision = "Send nudge" if probability >= threshold else "No nudge"
    logger.info(
        "Purchase probability: %.3f (threshold %.2f) -> %s",
        probability,
        threshold,
        decision,
    )
