# Model Card: Purchase-Intent Model

## 1. Model details

- **Name:** purchase-intent-model, version 1 (MLflow registry)
- **Type:** Random Forest classifier inside a scikit-learn pipeline (one-hot
  encoding for categories, log transform and scaling for numbers, class
  weights for the imbalance)
- **Author:** [your name], December 2026
- **Inputs:** 16 raw session behaviour fields and 3 engineered features
  (`TotalPages`, `TotalDuration`, `ProductPageShare`). `PageValues` is
  deliberately **not used**.
- **Output:** a purchase score from 0 to 1, and a yes/no decision
  ("send nudge") at a threshold of **0.29**.

## 2. Intended use

- Rank live shopping sessions to decide which ones get a marketing nudge
  (a discount, a free-shipping banner or a remarketing audience).
- Used by a growth or conversion-rate team, who set the threshold from their
  own purchase value and nudge cost.

## 3. Out-of-scope uses (do not use for)

- Decisions about a person that affect their rights, access or credit.
- Unfair pricing or treating groups of visitors differently.
- Linking scores to personal identifiers.
- Reading the score as a true probability (see limitations).
- Claiming that a behaviour **causes** a purchase. The model finds patterns,
  not causes.
- A different shop, market or traffic mix, without re-checking the results.

## 4. Data

- 12,000 anonymised shopping sessions, 17 input fields, 15.7% ended in a
  purchase. No personal fields and no missing values.
- 80% (9,600 sessions) for training and cross-validation, 20% (2,400
  sessions, 377 buyers) kept as a test set and looked at once.
- Sessions cover ten months. January and April are absent.

## 5. Performance (test set, threshold 0.29)

| Metric | Value |
|---|---|
| PR-AUC | 0.542 |
| Recall (buyers found) | 0.875 |
| Precision | 0.288 |
| ROC-AUC | 0.843 |

Confusion matrix: 330 buyers found, 47 missed, 815 non-buyers flagged,
1,208 non-buyers correctly left alone.

Expected profit on the test set (purchase value 500, nudge cost 50,
uplift 1.0): **107,750** at the chosen threshold, 97,000 at a threshold of
0.5, and 68,500 if every session is nudged.

For comparison, models that also used `PageValues` reached a
cross-validated PR-AUC of about 0.84. That feature is excluded because it may
not exist early in a visit.

**Performance by visitor type (test set):**

| Group | Sessions | Buyers | Recall | Precision | PR-AUC |
|---|---|---|---|---|---|
| Returning visitors | [fill in] | [fill in] | [fill in] | [fill in] | [fill in] |
| New visitors | [fill in] | [fill in] | [fill in] | [fill in] | [fill in] |

(Copy these from Cell 6 of `notebooks/04_xai.ipynb`. The "Other" group has too
few buyers to judge.)

## 6. How the model can be explained

- **SHAP** (main method): exact for tree models, shows how much each behaviour
  pushed one session's score up or down.
- **LIME** (second opinion): on 20 random test sessions, SHAP and LIME shared
  about 3 of their top 5 features on average.
- Overall, the strongest drivers are the number of product pages viewed, total
  pages, exit rate and bounce rate (check `docs/shap_global.png`).

## 7. Limitations

1. **No `PageValues`.** Scores are far lower than the 0.84 reached with it.
2. **The score is not a probability.** Class weights make the average score
   about 0.34, not the real purchase rate of 16%. Use it to rank and compare,
   not to quote a chance of buying.
3. **Low precision.** Only about 29% of flagged sessions buy, so most nudges
   go to non-buyers. This is accepted because a purchase is worth ten times a
   nudge.
4. **Uplift is assumed to be 1.0.** If only 30% of caught buyers are really
   persuaded, the best threshold is about 0.64 and profit falls sharply. The
   business should measure this with an A/B test.
5. **Weaker for new visitors** (see the table above, based on few buyers).
6. **One small dataset.** No check for change over time, and two months are
   missing.
7. **Correlated features share credit.** Page counts and durations move
   together, so single SHAP bars should not be read alone.
8. **Example costs.** The threshold uses example values (500 and 50).
   Replace them with the real ones.

## 8. Ethical considerations

The data is anonymised behaviour. The model uses no personal details, but the
same techniques could be used to track people, so any real deployment needs a
privacy review.

## 9. Maintenance

- Retrain with `python -m src.models.train_final`. Tests run with `pytest`.
- Every experiment is logged in MLflow (`python -m src.utils.mlflow_summary`).
- Suggested next checks: a data-drift check, probability calibration, and
  review whenever the traffic mix or prices change.

## Sample API Response (`POST /predict`)

Captured from the FastAPI service (`Random Forest`, threshold `0.29`, cached explainer at startup):

```json
{
  "prediction": 1,
  "purchase_score": 0.4911,
  "decision": "send_nudge",
  "threshold": 0.29,
  "confidence": "medium",
  "top_reasons": [
    {
      "feature": "ExitRates",
      "value": 0.024,
      "effect": "toward buying",
      "shap": 0.1018706415116974
    },
    {
      "feature": "ProductRelated",
      "value": 18,
      "effect": "away from buying",
      "shap": -0.06330416940670842
    },
    {
      "feature": "TotalPages",
      "value": 20,
      "effect": "away from buying",
      "shap": -0.06318577243478952
    },
    {
      "feature": "BounceRates",
      "value": 0.012,
      "effect": "toward buying",
      "shap": 0.0178920715656583
    },
    {
      "feature": "Month",
      "value": "Nov",
      "effect": "away from buying",
      "shap": -0.010092154954770782
    }
  ]
}