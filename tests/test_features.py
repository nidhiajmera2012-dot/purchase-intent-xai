import pandas as pd

from src.features.engineering import add_features


def make_row(**changes):
    row = {
        "Administrative": 2,
        "Administrative_Duration": 40.0,
        "Informational": 1,
        "Informational_Duration": 20.0,
        "ProductRelated": 7,
        "ProductRelated_Duration": 140.0,
        "VisitorType": "Returning_Visitor",
    }
    row.update(changes)
    return pd.DataFrame([row])


def test_new_columns_are_calculated_correctly():
    out = add_features(make_row()).iloc[0]
    assert out["TotalPages"] == 10
    assert out["TotalDuration"] == 200.0
    assert out["AvgTimePerProductPage"] == 20.0
    assert out["ProductPageShare"] == 0.7
    assert out["IsReturning"] == 1


def test_no_product_pages_gives_zero_not_error():
    out = add_features(make_row(ProductRelated=0, ProductRelated_Duration=0.0))
    assert out["AvgTimePerProductPage"].iloc[0] == 0
    assert out["ProductPageShare"].iloc[0] == 0


def test_session_with_no_pages_at_all():
    row = make_row(
        Administrative=0,
        Administrative_Duration=0.0,
        Informational=0,
        Informational_Duration=0.0,
        ProductRelated=0,
        ProductRelated_Duration=0.0,
        VisitorType="New_Visitor",
    )
    out = add_features(row).iloc[0]
    assert out["TotalPages"] == 0
    assert out["ProductPageShare"] == 0
    assert out["IsReturning"] == 0


def test_original_dataframe_is_not_changed():
    df = make_row()
    add_features(df)
    assert "TotalPages" not in df.columns
