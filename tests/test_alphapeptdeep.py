"""Public pipeline behavior with deterministic local fragments, no model downloads."""
import configparser
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from spectrum.psm_info import PSMInfo
from tests.test_pred_pipeline_corner import _SignalSplitDia, _psm2
from tools.deep_trainer.phase2.builder import _load_predictions
from tools.extraction_dependencies import extraction_dependencies
from tools.spec_trainer.src.prediction_protocol import check_prediction, training_prediction
from workflows import alphapeptdeep as apd
from workflows.alphapeptdeep_worker import predict, precursor_table
from workflows.pair_flow import PairFlow
from workflows.pred_integrate import apply_y1_policy, compute_speclib_i2_i3_j2
from workflows.prediction_config import PeptDeepSettings, prediction_contract, prediction_source, y1_policy
from workflows.single_work import single_pair_work


@pytest.fixture
def config(tmp_path):
    cfg = configparser.ConfigParser()
    cfg.read_dict({
        "input": {"raw_num": 1, "search_engine_type": 1},
        "general": {"feature_type": 0, "mass_tol_ppm": 10, "xic_cycle_window": 6},
        "speclib": {"source": "alphapeptdeep", "speclib_dir": "/inactive/old/library"},
        "alphapeptdeep": {"instrument": "Q Exactive HF", "nce": 27,
                         "model_zip": str(tmp_path/"model.zip"), "cache_dir": str(tmp_path/"cache")},
    })
    return cfg


def test_config_and_sources(config, tmp_path, lib_files):
    assert prediction_contract(config)["instrument"] == "QE"
    assert y1_policy(config) == "drop"
    cfg = config["speclib"]
    flow = PairFlow("test", config, str(tmp_path))
    psm = PSMInfo("PEPTIDEKACDM", 1, [], 10., 500., "raw", "")
    flow._light_result = SimpleNamespace(psm_info=[psm])
    cfg["source"] = "none"
    assert flow._build_pred_store() is None
    cfg.update(source="pPred", speclib_dir=str(lib_files),
               speclib_fasta=str(lib_files/"db.fasta"), speclib_mod=str(lib_files/"modification.ini"))
    assert y1_policy(config) == "keep"
    assert flow._build_pred_store().n_hit == 1
    del cfg["source"]
    assert prediction_source(config) == "ppred"
    assert flow._build_pred_store().n_hit == 1
    cfg["speclib_dir"] = ""
    assert flow._build_pred_store() is None
    config.remove_section("speclib")
    assert flow._build_pred_store() is None


@pytest.mark.parametrize("section,key,value", [
    ("speclib", "source", "typo"), ("speclib", "y1_policy", "auto"),
    ("alphapeptdeep", "instrument", "FTMS"), ("alphapeptdeep", "nce", "NaN"),
    ("alphapeptdeep", "nce", "0"), ("alphapeptdeep", "nce", "120"),
    ("general", "feature_type", "1"), ("alphapeptdeep", "fragmentation", "ETD"),
])
def test_invalid_options_fail_closed(config, section, key, value):
    config[section][key] = value
    with pytest.raises(ValueError):
        prediction_contract(config)


def test_preflight_checks_only_active_dependencies(config, tmp_path):
    ini = tmp_path / "cfg.ini"
    def active():
        with ini.open("w") as file:
            config.write(file)
        return extraction_dependencies(ini)

    assert active()[tmp_path/"model.zip"] == "file"
    assert not any("inactive" in str(p) for p in active())
    config["speclib"]["source"] = "off"
    assert set(active()) == {ini}
    config["speclib"]["source"] = "ppred"
    with pytest.raises(ValueError, match="speclib_fasta"):
        active()


def test_real_worker_interface_sorted_by_length(config):
    keys = [("SAFLCGVMK", ((4, 4), (7, 35)), 2), ("PEPTIDEK", (), 1)]
    identity = PeptDeepSettings.from_config(config).identity()

    class Manager:
        def predict_ms2(self, frame, batch_size):
            assert list(frame.mods) == ["Carbamidomethyl@C;Oxidation@M", ""]
            assert list(frame.mod_sites) == ["5;8", ""]
            assert frame.instrument.eq("QE").all() and frame.nce.eq(27).all()
            frame.sort_values("key_id", ascending=False, inplace=True, ignore_index=True)
            frame["frag_start_idx"] = [0, 7]
            frame["frag_stop_idx"] = [7, 15]
            return pd.DataFrame({col: np.arange(15) + 100*i
                                 for i, col in enumerate(identity["channels"])})

    result = predict(Manager(), keys, identity)
    np.testing.assert_array_equal(result[:, 0], [*range(7, 15), *range(7)])
    assert result[7, 2] == 214
    assert result.shape == (15, 4)
    for mod in [[(0, 999)], [(-1, 4)], [(0, 4)], [(10, 35)]]:
        with pytest.raises(ValueError, match="Unsupported modification"):
            precursor_table([("PEPTIDEK", mod, 2)], "QE", 27)


@pytest.fixture
def fake_model(config, monkeypatch):
    path = Path(config["alphapeptdeep"]["model_zip"])
    path.write_bytes(b"fake-model")
    monkeypatch.setattr(apd, "MODEL_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    calls = []

    def infer(settings, keys):
        calls.append((settings.instrument, settings.nce, list(keys)))
        a = np.zeros((sum(len(k[0])-1 for k in keys), 4), dtype="<f4")
        a[:, 0] = .25
        a[-1] = [.25, .5, 1., .5]
        return a

    monkeypatch.setattr(apd, "_infer", infer)
    return calls


def test_pair_flow_incremental_cache_and_charge_mask(config, fake_model, tmp_path):
    flow = PairFlow("test", config, str(tmp_path))
    p = PSMInfo("PEPTIDEK", 1, [], 10., 500., "raw", "")
    flow._light_result = SimpleNamespace(psm_info=[p, p])
    store = flow._build_pred_store()
    assert store.n_hit == 1 and store.n_miss == 0
    tasks, skipped = flow._build_raw_tasks({"x": [p]}, {"raw": "r.npz"}, 0, store)
    frags = tasks[0][0]["pred_frags"]
    assert skipped == 0 and frags["y", 6, 1] == 1
    assert ("y", 0, 1) not in frags and not any(z == 2 for _, _, z in frags)
    config["speclib"]["y1_policy"] = "half"
    assert flow._build_pred_store().get(("PEPTIDEK", (), 1))["frags"] == frags
    assert len(fake_model) == 1
    q = PSMInfo("PEPTIDEK", 2, [], 10., 500., "raw", "")
    flow._light_result.psm_info.append(q)
    actual = flow._build_pred_store().get(("PEPTIDEK", (), 2))["frags"]
    assert actual["y", 6, 2] == .5
    assert fake_model[-1][2] == [("PEPTIDEK", (), 2)]
    config["alphapeptdeep"]["nce"] = "28"
    flow._build_pred_store()
    config["alphapeptdeep"]["instrument"] = "Lumos"
    flow._build_pred_store()
    assert [(i,n,len(keys)) for i,n,keys in fake_model] == [
        ("QE",27,1), ("QE",27,1), ("QE",28,2), ("Lumos",28,2)]


def test_invalid_worker_result_never_populates_cache(config, fake_model, monkeypatch):
    settings = PeptDeepSettings.from_config(config)
    keys = {("PEPTIDEK", (), 2)}
    with monkeypatch.context() as patch:
        patch.setattr(apd, "_infer", lambda *_: np.full((7,4), np.nan))
        with pytest.raises(ValueError, match="Invalid"):
            apd.build_alphapeptdeep_store(settings, keys)
    assert apd.build_alphapeptdeep_store(settings, keys).n_hit == 1
    assert len(fake_model) == 1
    settings.model_zip.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        apd.build_alphapeptdeep_store(settings, keys)


def test_phase2_uses_same_predictions(config, fake_model):
    store, inputs = _load_predictions(config, [_psm2()], enabled=True)
    assert inputs[0]["prediction"] == prediction_contract(config)
    assert store.n_hit == 1
    assert len(fake_model) == 1
    assert _load_predictions(config, [_psm2()], enabled=False) == (None, [])


def test_default_y1_policy_in_worker_keeps_independent_features(config):
    pred = {("y", 11-i, 1): .6 for i in range(1, 7)}
    pred["y", 10, 1] = 1.

    def features():
        return single_pair_work(_psm2(), _SignalSplitDia(), config,
                                pred_frags=pred, speclib_enabled=True)

    dropped = features()
    config["speclib"]["source"] = "ppred"
    kept = features()
    assert dropped["n_fragments_in_F"] == 5
    assert kept["n_fragments_in_F"] == 6
    assert dropped["has_lib_pred"] == kept["has_lib_pred"] == 1
    for column in ("b_count", "y_count", "heavy_in_raw"):
        assert dropped[column] == kept[column]
    assert len(pred) == 6


def test_y1_removed_from_both_sides_before_top_k():
    rows = [dict(ion_type="y", ion_num=i, light_apex=16., heavy_apex=12., heavy_coelut=8.)
            for i in range(1,8)]
    pred = {("y", 7-i, 1): .6 for i in range(1,8)}
    pred["y",6,1], pred["y",6,2], pred["b",6,1] = .8, .2, .4
    half, weighted = apply_y1_policy(rows, pred, 8, "half")
    assert [weighted["y",6,z] for z in (1,2)] == [.4,.1]
    assert [half[0][c] for c in ("light_apex","heavy_apex","heavy_coelut")] == [8,6,4]
    removed, filtered = apply_y1_policy(rows, pred, 8, "drop")
    assert removed == rows[1:]
    assert all(("y",6,z) not in filtered for z in (1,2))
    assert filtered["b",6,1] == .4
    assert np.isnan(compute_speclib_i2_i3_j2(removed, filtered, 6, 8, 0.)["unexpected_heavy_fraction"])
    assert rows[0]["heavy_apex"] == 12 and pred["y",6,1] == .8


def test_prediction_dependent_models_require_matching_settings(config, tmp_path):
    col = ["spec_pattern_SA"]
    a, b = tmp_path/"a.csv", tmp_path/"b.csv"
    protocol = prediction_contract(config)
    a.write_text("spec_pattern_SA\n0.5\n")
    Path(str(a)+".extraction_audit.json").write_text(json.dumps({
        "prediction": protocol, "csv_sha256": hashlib.sha256(a.read_bytes()).hexdigest()}))
    assert training_prediction(col,[a]) == protocol
    with pytest.raises(ValueError, match="Prediction settings"):
        training_prediction(col,[a,b])
    for changed in (None, dict(protocol, nce=30), dict(protocol, y1_policy="keep")):
        with pytest.raises(ValueError, match="Prediction settings"):
            check_prediction(col, protocol, changed)
        check_prediction(["b_count"], protocol, changed)
    with pytest.raises(ValueError, match="Prediction settings"):
        check_prediction(col, None, protocol)
    with pytest.raises(ValueError, match="Prediction settings"):
        check_prediction(col, None, {"source": "ppred", "y1_policy": "keep"})


def test_cv_to_unlabeled_scoring_checks_prediction_metadata(config, tmp_path):
    pytest.importorskip("lightgbm")
    import yaml
    from tests.test_cv_train import _toy_cfg, _toy_df
    from tools.spec_trainer.src import cv_train
    from tools import score_identifications

    protocol = prediction_contract(config)
    train = tmp_path / "train.csv"
    _toy_df().rename(columns={"all_p75": "spec_pattern_SA"}).to_csv(train, index=False)
    audit = json.dumps({"prediction": protocol,
                        "csv_sha256": hashlib.sha256(train.read_bytes()).hexdigest()})
    Path(str(train) + ".extraction_audit.json").write_text(audit)
    cfg = _toy_cfg(tmp_path)
    cfg["data"].update(train_files=[str(train)], feature_cols=["spec_pattern_SA"])
    cfg["model"]["params"]["num_threads"] = 1
    recipe = tmp_path / "train.yaml"
    recipe.write_text(yaml.safe_dump(cfg))
    summary = cv_train.main(["--config", str(recipe), "--name", "apd",
                             "--logpath", str(tmp_path / "train.log")])
    assert summary["experiment"]["prediction"] == protocol

    data = tmp_path / "unknown.csv"
    pd.DataFrame({"spec_pattern_SA": [.7], "q_value": [.001]}).to_csv(data, index=False)
    metadata = Path(str(data) + ".extraction_audit.json")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    metadata.write_text(json.dumps({"prediction": protocol, "csv_sha256": digest}))
    args = ["--features", str(data), "--training-summary", cfg["output"]["result_path"],
            "--output-dir", str(tmp_path / "out")]
    assert score_identifications.main(args) == 0
    scored = pd.read_csv(tmp_path / "out/scored_identifications.csv")
    assert scored.score_status.tolist() == ["scored"] and "label" not in scored
    metadata.write_text(json.dumps({"prediction": dict(protocol, y1_policy="keep"), "csv_sha256": digest}))
    with pytest.raises(ValueError, match="Prediction settings"):
        score_identifications.main([*args[:-1], str(tmp_path / "mismatch")])
