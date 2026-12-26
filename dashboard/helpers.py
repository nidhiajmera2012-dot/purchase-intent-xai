import pandas as pd


def conversion_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.groupby(col, as_index=False)["Converted"].agg(["mean", "size"])
    return out.rename(columns={"mean": "conversion_rate", "size": "sessions"})


def funnel_counts(df: pd.DataFrame, exit_limit: float) -> dict:
    product = df[df["ProductRelated"] > 0]
    low_exit = product[product["ExitRates"] < exit_limit]
    return {
        "All sessions": len(df),
        "Viewed product pages": len(product),
        "Low exit rate": len(low_exit),
        "Purchased": int(low_exit["Converted"].sum()),
    }
