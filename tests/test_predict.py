from src.models.predict import predict_session

SESSION = {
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


def test_prediction_is_a_probability():
    probability = predict_session(SESSION)
    assert 0 <= probability <= 1


def test_unseen_browser_does_not_crash():
    session = {**SESSION, "Browser": 999}
    probability = predict_session(session)
    assert 0 <= probability <= 1


def test_engaged_session_scores_higher_than_bounce():
    engaged = {
        **SESSION,
        "ProductRelated": 80,
        "ProductRelated_Duration": 3000.0,
        "ExitRates": 0.01,
        "BounceRates": 0.0,
    }
    bounce = {
        **SESSION,
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "ProductRelated": 1,
        "ProductRelated_Duration": 5.0,
        "ExitRates": 0.2,
        "BounceRates": 0.2,
    }
    assert predict_session(engaged) > predict_session(bounce)
