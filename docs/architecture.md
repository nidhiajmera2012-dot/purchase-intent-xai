# Architecture and workflow

## System architecture

```mermaid
flowchart TB
    subgraph Data["Data layer"]
        CSV[ecommerce_sessions.csv] --> LOAD[Loader and schema check]
        LOAD --> FEAT[Feature engineering]
    end
    subgraph ML["ML layer"]
        FEAT --> TRAIN[Preprocessing and model pipeline]
        TRAIN --> MODEL[(best_model.joblib)]
        TRAIN --> MLFLOW[(MLflow runs and registry)]
        TRAIN --> REPORTS[(reports folder)]
    end
    subgraph Serving["Serving layer"]
        MODEL --> API[FastAPI and SHAP, port 8000]
        DASH[Streamlit dashboard, port 8501] -->|session| API
        API -->|score and reasons| DASH
        REPORTS --> DASH
        CSV --> DASH
    end
    subgraph Ops["MLOps layer"]
        CI[GitHub Actions] --> IMAGE[API Docker image]
        COMPOSE[Docker Compose] --> API
        COMPOSE --> DASH
    end
```

`config.yaml` and logging are shared by the Python code in `src`.

## Workflow: from data to an explained prediction

```mermaid
flowchart TD
    A[Load and validate the CSV] --> B[Add behaviour features]
    B --> C[Split into training and test data]
    C --> D[Compare six models with 5-fold cross-validation]
    D --> E[Choose the threshold from profit, on training data]
    E --> F[Train Random Forest and evaluate on test data]
    F --> G[Save model and register it in MLflow]
    G --> H[API loads the model at startup]
    I[New session] --> J[Validate with Pydantic]
    H --> J
    J --> K[Same features and preprocessing]
    K --> L[Purchase score]
    L --> M{Score at or above threshold?}
    M -->|Yes| N[Send nudge]
    M -->|No| O[No nudge]
    N --> P[Return decision, confidence and SHAP reasons]
    O --> P
```

`PageValues` is not used by the final model. LIME is used offline for checking individual sessions; the API explains with SHAP.