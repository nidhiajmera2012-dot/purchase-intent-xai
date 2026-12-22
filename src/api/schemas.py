from typing import Any

from pydantic import BaseModel, ConfigDict, Field, create_model

# The type and the rules for every raw column a visitor session can have.
# Categories (Month, VisitorType and the ID columns) accept any value, because the
# model ignores categories it has never seen instead of failing.
FIELD_RULES = {
    "Administrative": (int, Field(ge=0)),
    "Administrative_Duration": (float, Field(ge=0, allow_inf_nan=False)),
    "Informational": (int, Field(ge=0)),
    "Informational_Duration": (float, Field(ge=0, allow_inf_nan=False)),
    "ProductRelated": (int, Field(ge=0)),
    "ProductRelated_Duration": (float, Field(ge=0, allow_inf_nan=False)),
    "BounceRates": (float, Field(ge=0, le=1, allow_inf_nan=False)),
    "ExitRates": (float, Field(ge=0, le=1, allow_inf_nan=False)),
    "PageValues": (float, Field(ge=0, allow_inf_nan=False)),
    "SpecialDay": (float, Field(ge=0, le=1, allow_inf_nan=False)),
    "Month": (str, Field(min_length=1)),
    "OperatingSystems": (int, Field(ge=0)),
    "Browser": (int, Field(ge=0)),
    "Region": (int, Field(ge=0)),
    "TrafficType": (int, Field(ge=0)),
    "VisitorType": (str, Field(min_length=1)),
    "Weekend": (bool, Field()),
}

EXAMPLE = {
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


def build_session_model(raw_cols: list):
    """Build the input model from the list of columns the final model needs."""
    fields = {col: FIELD_RULES[col] for col in raw_cols}
    example = {col: EXAMPLE[col] for col in raw_cols}
    return create_model(
        "Session",
        __config__=ConfigDict(json_schema_extra={"examples": [example]}),
        **fields,
    )


class Reason(BaseModel):
    feature: str
    value: Any
    effect: str
    shap: float


class PredictionResponse(BaseModel):
    prediction: int = Field(description="1 = predicted buyer (score above threshold)")
    purchase_score: float = Field(
        description="Model score from 0 to 1, not a true probability"
    )
    decision: str
    threshold: float
    confidence: str = Field(description="How far the score is from the threshold")
    top_reasons: list[Reason]
