import pandas as pd

from dashboard.helpers import conversion_by, funnel_counts

DF = pd.DataFrame(
    {
        "ProductRelated": [0, 5, 5],
        "ExitRates": [0.2, 0.01, 0.1],
        "Converted": [0, 1, 0],
        "Month": ["May", "May", "Nov"],
    }
)


def test_funnel_counts():
    assert list(funnel_counts(DF, 0.05).values()) == [3, 2, 1, 1]


def test_conversion_by_month():
    assert conversion_by(DF, "Month").conversion_rate.tolist() == [0.5, 0.0]
