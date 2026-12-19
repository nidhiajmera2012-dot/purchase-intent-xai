import numpy as np
import pandas as pd


def profit_curve(
    y_true,
    proba,
    purchase_value: float,
    intervention_cost: float,
    uplift: float = 1.0,
    thresholds=None,
) -> pd.DataFrame:
    """Expected profit for many thresholds.

    profit = (buyers caught x uplift x purchase value) - (sessions flagged x cost)
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.01)

    rows = []
    for t in thresholds:
        flagged_mask = proba >= t
        flagged = int(flagged_mask.sum())
        caught = int((flagged_mask & (y_true == 1)).sum())
        rows.append(
            {
                "threshold": round(float(t), 2),
                "flagged": flagged,
                "caught": caught,
                "precision": caught / flagged if flagged else 0.0,
                "recall": caught / (y_true == 1).sum(),
                "profit": caught * uplift * purchase_value
                - flagged * intervention_cost,
            }
        )
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame) -> pd.Series:
    """Return the row of the curve with the highest profit."""
    return curve.loc[curve["profit"].idxmax()]
