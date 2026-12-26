import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from helpers import conversion_by, funnel_counts

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_config, load_data

REPORTS = ROOT / "reports"
API = os.getenv("API_URL", "http://127.0.0.1:8000")
COUNTS = ["Administrative", "Informational", "ProductRelated"]
TIMES = [name + "_Duration" for name in COUNTS]
RATES = ["BounceRates", "ExitRates", "SpecialDay"]
CHOICES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

st.set_page_config(page_title="Purchase intent", layout="wide")


@st.cache_data
def sessions():
    config = load_config()
    config["data_path"] = ROOT / config["data_path"]
    return load_data(config)


def report(name):
    path = REPORTS / name
    if not path.exists():
        st.info(f"{name} is missing. Run: python -m src.models.save_reports")
        st.stop()
    return path


def overview():
    df = sessions()
    st.write("Finds shopping sessions worth a nudge.")
    left, right = st.columns(2)
    left.metric("Sessions", f"{len(df):,}")
    right.metric("Conversion rate", f"{df.Converted.mean():.1%}")
    st.warning(
        "PageValues is excluded because it leaks the outcome. Profit assumes "
        "uplift 1.0, which is unmeasured. Test it with an A/B test."
    )


def funnel():
    df = sessions()
    limit = df["ExitRates"].median()
    for col in ["Month", "VisitorType"]:
        picked = st.multiselect(col, sorted(df[col].unique()))
        if picked:
            df = df[df[col].isin(picked)]
    if df.empty:
        st.info("No sessions match these filters.")
        return
    counts = funnel_counts(df, limit)
    st.plotly_chart(px.funnel(x=list(counts.values()), y=list(counts.keys())))
    st.caption(f"{counts['Purchased']:,} sessions pass every step and buy.")
    for col in ["Month", "VisitorType", "TrafficType", "Weekend"]:
        table = conversion_by(df, col)
        table[col] = table[col].astype(str)
        st.plotly_chart(
            px.bar(table, x=col, y="conversion_rate", hover_data=["sessions"])
        )
        best = table.loc[table.conversion_rate.idxmax()]
        st.caption(
            f"Highest: {best[col]}, {best.conversion_rate:.1%} "
            f"of {best.sessions:,} sessions."
        )


def live():
    df = sessions()
    with st.form("score"):
        boxes = st.columns(3)
        row = {}
        for i, name in enumerate(COUNTS + TIMES + RATES):
            box = boxes[i % 3]
            if name in COUNTS:
                row[name] = box.number_input(
                    name, min_value=0, value=int(df[name].median())
                )
            else:
                row[name] = box.number_input(
                    name,
                    min_value=0.0,
                    max_value=1.0 if name in RATES else None,
                    value=float(df[name].median()),
                    format="%.3f",
                )
        for i, name in enumerate(CHOICES):
            options = sorted(df[name].unique().tolist())
            row[name] = boxes[i % 3].selectbox(name, options)
        sent = st.form_submit_button("Score session")
    if not sent:
        return
    try:
        response = requests.post(f"{API}/predict", json=row, timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"Could not score. Is the API running at {API}? ({error})")
        return
    result = response.json()
    a, b, c = st.columns(3)
    a.metric("Score (not a probability)", result["purchase_score"])
    b.metric("Decision", result["decision"].replace("_", " "))
    c.metric("Confidence", result["confidence"])
    reasons = pd.DataFrame(result["top_reasons"])
    st.plotly_chart(
        px.bar(
            reasons,
            x="shap",
            y="feature",
            color="effect",
            orientation="h",
            color_discrete_map={
                "toward buying": "green",
                "away from buying": "red",
            },
        )
    )


def comparison():
    table = pd.read_csv(report("model_comparison.csv"))
    st.plotly_chart(
        px.bar(table, x="model", y="pr_auc", color="pagevalues", barmode="group")
    )
    st.dataframe(table)


def explain():
    st.image(str(report("shap_global.png")))
    st.write(
        "Longer bars mean the feature moves scores more. The chart does not show "
        "direction, or cause and effect."
    )


def performance():
    final = json.loads(report("final_metrics.json").read_text())
    st.json(final["metrics"])
    st.plotly_chart(
        px.imshow(
            final["confusion_matrix"],
            text_auto=True,
            x=["No buy", "Buy"],
            y=["No buy", "Buy"],
            labels={"x": "Predicted", "y": "Actual"},
        )
    )
    curve = pd.read_csv(report("profit_curve.csv"))
    figure = px.line(curve, x="threshold", y="profit")
    figure.add_vline(x=final["threshold"], line_dash="dash")
    st.plotly_chart(figure)
    try:
        st.json(requests.get(f"{API}/health", timeout=3).json())
    except requests.RequestException:
        st.error("The API is not reachable.")
    st.dataframe(pd.read_csv(report("mlflow_runs.csv")))


PAGES = {
    "Overview": overview,
    "Live scoring": live,
    "Funnel analytics": funnel,
    "Model comparison": comparison,
    "Explainability": explain,
    "Performance": performance,
}
choice = st.sidebar.radio("Section", list(PAGES))
st.title(choice)
PAGES[choice]()
