"""Guards for extracting and scoring prediction-dependent models."""
import configparser
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from artifact_identity import sha256_file
from spectrum.light_result import LightResult
from tools.spec_trainer.src.prediction_protocol import (
    check_prediction, read_prediction, training_prediction,
)
from workflows.prediction_config import prediction_contract
from workflows.pred_store import normalize_key

FEATURE = "spec_pattern_SA"


def config():
    c = configparser.ConfigParser()
    c.read_dict({
        "speclib": {"source": "alphapeptdeep", "pred_top_k": "6"},
        "alphapeptdeep": {"instrument": "QE", "nce": 27},
        "general": {"mass_tol_ppm": 10, "xic_cycle_window": 6, "labeling": "silac"},
    })
    return c


def write_metadata(table, protocol):
    Path(str(table) + ".extraction_audit.json").write_text(
        json.dumps({"prediction": protocol, "status": "complete", "csv_sha256": sha256_file(table)})
    )


def test_control_default_y1_and_changed_energy():
    c = config()
    original = prediction_contract(c)
    assert original["y1_policy"] == "drop"
    c["alphapeptdeep"]["nce"] = "30"
    with pytest.raises(ValueError):
        check_prediction([FEATURE], original, prediction_contract(c))


@pytest.mark.parametrize("option,new_value", [
    ("labeling", "n15"), ("mass_tol_ppm", "25"), ("xic_cycle_window", "12"),
])
def test_model_rejects_changed_extraction_conditions(option, new_value):
    c = config()
    original = prediction_contract(c)
    c["general"][option] = new_value
    with pytest.raises(ValueError):
        check_prediction([FEATURE], original, prediction_contract(c))


@pytest.mark.parametrize("top_k", ["0", "-1"])
def test_invalid_top_k_rejected_at_configuration(top_k):
    c = config()
    c["speclib"]["pred_top_k"] = top_k
    with pytest.raises(ValueError):
        prediction_contract(c)


def test_disabled_prediction_ignores_unused_top_k():
    from tests.test_pred_pipeline_corner import _SignalSplitDia, _psm2, _cfg2
    from workflows.single_work import single_pair_work

    c = _cfg2()
    c["speclib"].update(source="none", pred_top_k="obsolete")
    assert prediction_contract(c)["source"] == "none"
    result = single_pair_work(_psm2(), _SignalSplitDia(), c,
                              pred_frags=None, speclib_enabled=False)
    assert "has_lib_pred" not in result


def parse_example(tmp_path, engine, *, unknown):
    path = tmp_path / "input.parquet"
    report = LightResult()
    if engine == "diann":
        modified = "PEPM(Oxidation)IDEK" if unknown else "PEPM(UniMod:35)IDEK"
        rows = [{"Stripped.Sequence": "PEPMIDEK", "Modified.Sequence": seq,
                 "Precursor.Charge": 2, "RT": 1.0, "Precursor.Mz": 500.0,
                 "Run": "r", "Protein.Names": "A", "Q.Value": 0.001, "Decoy": 0}
                for seq in ("PEPMIDEK", modified)]
        loader = report._load_from_dia_nn_input
    else:
        modified = "Foo@M" if unknown else "Oxidation@M"
        rows = [{"precursor.sequence": "PEPMIDEK", "precursor.charge": 2,
                 "precursor.rt.observed": 60.0, "precursor.mz.observed": 500.0,
                 "raw.name": "r", "pg.genes": "A", "precursor.qval": 0.001,
                 "precursor.decoy": 0, "precursor.mods": name, "precursor.mod_sites": site}
                for name, site in (("", ""), (modified, "4"))]
        loader = report._load_from_alphadia_input
    pd.DataFrame(rows).to_parquet(path, index=False)
    loader(path)
    return [normalize_key(r._sequence, r._modify, r._charge) for r in report.psm_info]


@pytest.mark.parametrize("engine", ["diann", "alphadia"])
def test_control_known_oxidation_has_a_distinct_key(tmp_path, engine):
    keys = parse_example(tmp_path, engine, unknown=False)
    assert keys == [("PEPMIDEK", (), 2), ("PEPMIDEK", ((3, 35),), 2)]


@pytest.mark.parametrize("engine", ["diann", "alphadia"])
def test_unknown_modification_never_reuses_unmodified_key(tmp_path, engine):
    with pytest.raises(ValueError, match="modification"):
        parse_example(tmp_path, engine, unknown=True)


def test_unknown_training_protocol_cannot_inherit_unverified_ppred_top_k(tmp_path):
    train, external = tmp_path / "train.csv", tmp_path / "test.csv"
    for f in (train, external):
        pd.DataFrame({FEATURE: [0.7]}).to_csv(f, index=False)
    c = config()
    c["speclib"].update(source="ppred", speclib_dir="old", pred_top_k="77")
    protocol = prediction_contract(c)
    write_metadata(external, protocol)
    with pytest.raises(ValueError):
        training_prediction([FEATURE], [train, external])


def test_prediction_features_need_metadata_or_explicit_legacy_opt_in():
    with pytest.raises(ValueError):
        check_prediction([FEATURE], None, None)


def test_scoring_export_carries_prediction_settings(tmp_path):
    from tools.scoring_input import export_scoring_input
    from workflows.pair_flow import PairFlow

    protocol = prediction_contract(config())
    pd.DataFrame([dict(experiment_sample_id="k1", source_row_id="r1",
                       source_engine="diann", source_row_index=1, source_q_value=.001,
                       status="planned")]).to_csv(tmp_path / "source_rows.csv", index=False)
    (tmp_path / "heavy_range_filter_audit.json").write_text(json.dumps({"dropped": []}))
    frame = pd.DataFrame([dict(experiment_sample_id="k1", q_value=.001, spec_pattern_SA=.68)])
    PairFlow._publish_results(frame, tmp_path / "features.csv", dict(
        prediction=protocol, n_scheduled=1, n_accounted=1, n_successful_before_postfilter=1,
        n_failed_or_unreturned=0, n_skipped_unknown_raw=0, n_filtered_heavy_out_of_range=0,
        n_output=1, pool_broken=False))
    export_scoring_input(tmp_path)
    assert read_prediction(tmp_path / "features.csv") == protocol
    assert read_prediction(tmp_path / "scoring_input.csv") == protocol


def test_scoring_respects_evidence_common_without_labels(tmp_path):
    pytest.importorskip("lightgbm")
    from tests.test_cv_train import _toy_cfg, _toy_df
    from tools import score_identifications
    from tools.spec_trainer.src import cv_train
    from tools.spec_trainer.src.cohort import COHORT_DEFINITIONS

    protocol = prediction_contract(config())
    train, data = tmp_path / "train.csv", tmp_path / "input.csv"
    rules = dict(COHORT_DEFINITIONS["evidence_common"])
    frame = _toy_df().rename(columns={"all_p75": FEATURE}).assign(**rules)
    frame.to_csv(train, index=False)
    write_metadata(train, protocol)
    cfg = _toy_cfg(tmp_path)
    cfg["data"].update(train_files=[str(train)], feature_cols=[FEATURE], cohort="evidence_common")
    cfg["model"]["params"]["num_threads"] = 1
    recipe = tmp_path / "toy.yaml"
    recipe.write_text(yaml.safe_dump(cfg))
    cv_train.main(["--config", str(recipe), "--name", "review",
                   "--logpath", str(tmp_path / "train.log")])
    candidates = frame.iloc[:3].drop(columns=["label"]).assign(
        q_value=.001, has_lib_pred=[1, 0, 1], precursor_xic_empty=[0, 0, 1])
    candidates.loc[candidates.index[1], FEATURE] = float("nan")
    candidates.to_csv(data, index=False)
    write_metadata(data, protocol)
    out = tmp_path / "scores"
    score_identifications.main(["--features", str(data), "--training-summary",
                                cfg["output"]["result_path"], "--output-dir", str(out)])
    result = pd.read_csv(out / "scored_identifications.csv")
    assert result.score_status.tolist() == [
        "scored", "ineligible_has_lib_pred", "ineligible_precursor_xic_empty"]
    assert result.filter(regex=r"_(suspicious|error_vote_fraction)$").iloc[1:].isna().all().all()
    assert result.trust_score.notna().tolist() == [True, False, False]


def test_corrupt_or_stale_audit_is_rejected(tmp_path):
    path = tmp_path / "features.csv"
    path.write_text("spec_pattern_SA\n0.7\n")
    write_metadata(path, prediction_contract(config()))
    alias = tmp_path / "link.csv"
    alias.symlink_to(path)
    assert read_prediction(alias) == prediction_contract(config())
    path.write_text("spec_pattern_SA\n0.1\n")
    with pytest.raises(ValueError, match="digest"):
        read_prediction(alias)


def test_legacy_ppred_is_explicit_and_test_inputs_only_validate(tmp_path):
    c = config()
    c["speclib"].update(source="ppred", speclib_dir="dir")
    ini = tmp_path / "old.ini"
    with ini.open("w") as f:
        c.write(f)
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    for p in (train, test):
        p.write_text("spec_pattern_SA\n0.7\n")
    protocol = prediction_contract(c)
    write_metadata(test, protocol)
    with pytest.raises(ValueError, match="Prediction settings"):
        training_prediction([FEATURE], [train], test_files=[test])
    assert training_prediction([FEATURE], [train], test_files=[test], legacy_ini=ini) == protocol
    write_metadata(test, dict(protocol, pred_top_k=77))
    with pytest.raises(ValueError, match="Prediction settings"):
        training_prediction([FEATURE], [train], test_files=[test], legacy_ini=ini)


@pytest.mark.parametrize("key,value", [
    ("pred_signal_alpha", "NaN"), ("pred_presence_floor", "inf"),
    ("pred_signal_alpha", "-1"), ("pred_presence_floor", "-1"),
])
def test_invalid_peak_controls(key, value):
    c = config()
    c["speclib"][key] = value
    with pytest.raises(ValueError, match=key):
        prediction_contract(c)


def test_strict_pfind_modification_failure():
    from spectrum.pfind_parser import parse_pfind_modify
    for mods in ["3,Unknown[X];", "invalid"]:
        with pytest.raises(ValueError, match="pFind modification"):
            parse_pfind_modify(mods, strict=True)


def test_scoring_honors_observed_only_eligibility_and_detects_schema_drift():
    from tests.test_score_identifications import members
    from tools.score_identifications import score_identifications
    from tools.spec_trainer.src.cohort import COHORT_DEFINITIONS

    df = pd.DataFrame([dict(COHORT_DEFINITIONS["evidence_observed"])]).assign(
        q_value=0.001, feature=0.8, has_lib_pred=0)
    scored, _ = score_identifications(df, ["feature"], members([[.7]]), cohort="evidence_observed")
    assert scored.score_status.tolist() == ["scored"]
    with pytest.raises(ValueError, match="cohort rules"):
        score_identifications(df, ["feature"], members([[.7]]),
                              cohort="evidence_common", cohort_rules=[])
    with pytest.raises(ValueError, match="requires missing columns"):
        score_identifications(df.drop(columns=["has_lib_pred"]), ["feature"], members([[.7]]),
                              cohort="evidence_common")


def test_repeated_site_rejected_before_prediction():
    from workflows.alphapeptdeep_worker import precursor_table

    with pytest.raises(ValueError, match="Duplicate modification"):
        precursor_table([("AMCPEP", [(1, 35), (1, 35)], 2)], "QE", 27)


def test_ppred_converts_sites_and_ids_without_changing_public_keys():
    from types import SimpleNamespace as Node
    from workflows.pred_store import build_pred_store

    seq = "MTCPEP"
    key = (seq, ((0, 35), (2, 4)), 2)
    unknown = (seq, ((0, 37),), 2)
    wrong_site = (seq, ((1, 35),), 2)
    missing = (seq, (), 2)
    peptide = Node(sequence=seq, mods=[(1, 71), (3, 12)], pred_rt=None,
                   pred_ms2={2: [Node(ion_type="b", frag_pos=0, frag_charge=1, intensity=.8)]})
    library = Node(mods_by_id={
        12: Node(name="Carbamidomethyl[C]", mod_id=12),
        71: Node(name="Oxidation[M]", mod_id=71),
    }, iter_peptides=lambda **kwargs: [peptide])
    wanted = {key, unknown, wrong_site, missing}
    store = build_pred_store(library, wanted, mod_mapping="unimod")
    assert store.get(key)["frags"] == {("b", 0, 1): .8}
    assert (store.n_hit, store.n_miss) == (1, 3)
    assert build_pred_store(library, wanted).n_hit == 0


def test_ppred_mapping_part_of_protocol():
    c = config()
    c["speclib"].update(source="ppred", speclib_dir="lib")
    original = prediction_contract(c)
    assert original["ppred_mod_mapping"] == "legacy"
    c["speclib"]["ppred_mod_mapping"] = "unimod"
    with pytest.raises(ValueError, match="Prediction settings"):
        check_prediction([FEATURE], original, prediction_contract(c))
    c["speclib"]["ppred_mod_mapping"] = "unsupported"
    with pytest.raises(ValueError, match="ppred_mod_mapping"):
        prediction_contract(c)
