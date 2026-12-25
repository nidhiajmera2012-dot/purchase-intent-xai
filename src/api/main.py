import os
import time

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.schemas import PredictionResponse, build_session_model
from src.config.settings import load_config
from src.explain.shap_explainer import ShapExplainer
from src.features.engineering import add_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model.joblib")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME")

def create_app(model_path: str = MODEL_PATH) -> FastAPI:
    config = load_config()

    # everything below is loaded ONCE, when the service starts
    try:
        artifact = joblib.load(model_path)
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Model file not found: {model_path}. "
            "Train it first with: python -m src.models.train_final"
        ) from error
    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    threshold = artifact["threshold"]
    explainer = ShapExplainer(pipeline, feature_cols)

    # the API input is built from the columns the saved model really uses
    raw_cols = [c for c in feature_cols if c not in config["engineered_cols"]]
    Session = build_session_model(raw_cols)

    app = FastAPI(title="Purchase-intent API", version="1.0")

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, error: RequestValidationError):
        # a short, safe error message (it never repeats the bad input back)
        details = [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
            for e in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s -> %d (%.0f ms)",
            request.method,
            request.url.path,
            response.status_code,
            ms,
        )
        return response

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": artifact["model_name"],
            "threshold": threshold,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(session: Session):
        row = add_features(pd.DataFrame([session.model_dump()]))[feature_cols]
        score = float(pipeline.predict_proba(row)[0, 1])

        gap = abs(score - threshold)
        if gap >= 0.3:
            confidence = "high"
        elif gap >= 0.1:
            confidence = "medium"
        else:
            confidence = "low"

        reasons = explainer.top_reasons(row, top_n=5)
        for reason in reasons:
            value = reason["value"]
            reason["value"] = value.item() if hasattr(value, "item") else value

        is_buyer = score >= threshold
        return PredictionResponse(
            prediction=int(is_buyer),
            purchase_score=round(score, 4),
            decision="send_nudge" if is_buyer else "no_nudge",
            threshold=threshold,
            confidence=confidence,
            top_reasons=reasons,
        )

    return app


app = create_app()
