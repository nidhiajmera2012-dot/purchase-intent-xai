import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add behaviour features to the raw session data."""
    df = df.copy()

    # total pages seen and total time spent
    df["TotalPages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    df["TotalDuration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )

    # ratios: replace 0 with NaN before dividing, then use 0 if there were no pages
    product_pages = df["ProductRelated"].replace(0, float("nan"))
    total_pages = df["TotalPages"].replace(0, float("nan"))
    df["AvgTimePerProductPage"] = (
        df["ProductRelated_Duration"] / product_pages
    ).fillna(0)
    df["ProductPageShare"] = (df["ProductRelated"] / total_pages).fillna(0)

    # returning visitor flag (1 or 0)
    df["IsReturning"] = (df["VisitorType"] == "Returning_Visitor").astype(int)

    return df
