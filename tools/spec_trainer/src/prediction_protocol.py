"""Keep prediction-dependent models paired with their extraction settings."""
import configparser
import json
from pathlib import Path
import sys

if __package__:
    from .feature_groups import MS2_PREDICTED_FEATURES
else:
    from feature_groups import MS2_PREDICTED_FEATURES

# cv_train.py can be invoked directly from outside the project root.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from artifact_identity import sha256_file
from tools.extraction_integrity import reject_partial_extraction


def legacy_ppred(ini):
    """Explicit declaration for pre-audit pPred inputs, never inferred from other files."""
    if not ini:
        return None
    from workflows.prediction_config import prediction_contract
    config = configparser.ConfigParser()
    with Path(ini).expanduser().open() as handle:
        config.read_file(handle)
    protocol = prediction_contract(config)
    if (protocol["source"] != "ppred" or protocol["y1_policy"] != "keep"
            or protocol["ppred_mod_mapping"] != "legacy"):
        raise ValueError("Legacy inputs require their original pPred INI with y1_policy=keep and legacy mapping")
    return protocol


def read_prediction(path):
    path = Path(path).expanduser()
    reject_partial_extraction(path)
    result = None
    for source in dict.fromkeys((path, path.resolve())):
        audit = Path(str(source) + ".extraction_audit.json")
        if not audit.exists() and not audit.is_symlink():
            continue
        record = json.loads(audit.read_text())
        if record.get("status", "complete") != "complete":
            raise ValueError(f"Incomplete extraction audit: {audit}")
        protocol = record.get("prediction")
        if protocol is None:  # Historical accounting-only audit.
            continue
        if (not isinstance(protocol, dict) or not record.get("csv_sha256")
                or record["csv_sha256"] != sha256_file(path)):
            raise ValueError(f"Missing or mismatched feature CSV digest in {audit}")
        if result is not None and result != protocol:
            raise ValueError(f"Conflicting prediction settings for {path}")
        result = protocol
    return result


def _bound(protocol):
    if not isinstance(protocol, dict):
        return False
    required = {"source", "y1_policy", "pred_top_k", "pred_signal_alpha", "pred_presence_floor"}
    if protocol.get("source") == "alphapeptdeep":
        required.update({"instrument", "nce", "model", "weights_sha256", "peptdeep",
                         "fragmentation", "channels", "encoding"})
    elif protocol.get("source") == "ppred":
        if protocol.get("ppred_mod_mapping") not in {"legacy", "unimod"}:
            return False
    else:
        return False
    conditions = protocol.get("extraction")
    return (required <= protocol.keys() and isinstance(conditions, dict)
            and {"labeling", "mass_tol_ppm", "xic_cycle_window", "centroid_enabled",
                 "centroid_rel_threshold"} <= conditions.keys())


def check_prediction(features, trained, actual, *, legacy=None):
    if not MS2_PREDICTED_FEATURES.intersection(features):
        return
    trained = legacy if trained is None else trained
    actual = legacy if actual is None else actual
    if _bound(trained) and trained == actual:
        return
    raise ValueError("Prediction settings do not match the training data or are missing. "
                     "Keep each feature CSV with its .extraction_audit.json and use "
                     f"a compatible model. Expected {trained!r}, got {actual!r}")


def training_prediction(features, files, *, test_files=(), legacy_ini=None):
    if not MS2_PREDICTED_FEATURES.intersection(features):
        return None
    if not files:
        raise ValueError("Missing training inputs for prediction features")
    legacy = legacy_ppred(legacy_ini)
    expected = read_prediction(files[0])
    if expected is None:
        expected = legacy
    check_prediction(features, expected, expected)
    for path in [*files[1:], *test_files]:
        check_prediction(features, expected, read_prediction(path), legacy=legacy)
    return expected
