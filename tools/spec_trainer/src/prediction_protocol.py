"""Keep prediction-dependent models paired with their extraction settings."""
import json
from pathlib import Path

if __package__:
    from .feature_groups import MS2_PREDICTED_FEATURES
else:
    from feature_groups import MS2_PREDICTED_FEATURES


def read_prediction(path):
    audit = Path(str(path) + ".extraction_audit.json")
    if not audit.is_file():
        return None
    return json.loads(audit.read_text()).get("prediction")


def check_prediction(features, trained, actual):
    if not MS2_PREDICTED_FEATURES.intersection(features):
        return
    if trained == actual:
        return
    # Before source selection, prediction columns could only come from pPred.
    known = trained or actual
    if ((trained is None or actual is None) and known.get("source") == "ppred"
            and known.get("y1_policy") == "keep"):
        return
    raise ValueError("Prediction settings do not match the training data. "
                     "Keep each feature CSV with its .extraction_audit.json and use "
                     f"a compatible model. Expected {trained!r}, got {actual!r}")


def training_prediction(features, files):
    if not MS2_PREDICTED_FEATURES.intersection(features):
        return None
    protocols = [read_prediction(path) for path in files]
    expected = next((p for p in protocols if p is not None), None)
    for p in protocols:
        check_prediction(features, expected, p)
    return expected
