# Guides

## Install guide

You need Git and Python 3.13. Docker Desktop is needed only for the Docker option.

```powershell
git clone https://github.com/nidhiajmera2012-dot/purchase-intent-xai
cd purchase-intent-xai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.models.train_final
pytest
```

Then start the project in one of two ways.

**Docker:** `docker compose up --build`

**Without Docker**, use two PowerShell windows, each in the project folder with `venv` activated:

```powershell
python -m uvicorn src.api.main:app --port 8000
```

```powershell
streamlit run dashboard/app.py
```

The dashboard is at http://localhost:8501.

## User guide

Pick a section in the left sidebar.

| Section | What you can do |
|---|---|
| Overview | See the number of sessions and the conversion rate |
| Live scoring | Enter a session and press **Score session** |
| Funnel analytics | Filter by month and visitor type, and compare conversion rates |
| Model comparison | Compare six models, with and without `PageValues` |
| Explainability | See which behaviours move scores most |
| Performance | See test metrics, the confusion matrix, the profit curve, API health and MLflow runs |

How to read a result:

- **Score:** from 0 to 1. Higher means more likely to buy. It is not a true probability.
- **Decision:** a nudge is sent when the score reaches the threshold (0.29).
- **Confidence:** how far the score is from the threshold.
- **Chart:** green behaviours push toward buying, red ones away.

The profit figures assume every flagged buyer is persuaded by the nudge. This has not been measured.

## API docs

Base address: `http://127.0.0.1:8000`. Interactive page: `/docs`.

### GET /health

Shows that the service is ready, with the model name and threshold.

### POST /predict

Send one session as JSON. A full example is in [sample_predict_request.json](sample_predict_request.json), and its reply is in [sample_predict_response.json](sample_predict_response.json).

| Fields | Type |
|---|---|
| `Administrative`, `Informational`, `ProductRelated` | whole number, 0 or more |
| The three `_Duration` fields | number, 0 or more (seconds) |
| `BounceRates`, `ExitRates`, `SpecialDay` | number from 0 to 1 |
| `Month`, `VisitorType` | text |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | whole-number ID |
| `Weekend` | true or false |

`PageValues` is optional and ignored.

The reply contains `prediction`, `purchase_score`, `decision`, `threshold`, `confidence` and `top_reasons`. Missing or invalid fields return status 422 with the field name.
