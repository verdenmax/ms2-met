"""Inference must not invent truth or calibrate on the external report."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tools.score_identifications import load_ensemble, main, score_identifications
from tools.spec_trainer.src.cv_core import METRIC_SEMANTICS_VERSION


class Scores:
    def __init__(self, values):
        self.values = values

    def predict(self, frame, validate_features=True):
        return np.asarray(self.values)


def members(values):
    return [(Scores(v), {'fpr_5': {'error_threshold': 0.5, 'target_fpr': 0.05}}, {})
            for v in values]


def test_external_confusion_and_unscored_rows():
    # Errors positive: TP=2 FP=1 FN=1 TN=4. Unavailable and q>1% excluded.
    frame = pd.DataFrame({
        'feature': range(10), 'q_value': [0.01] * 9 + [0.02],
        'heavy_out_of_range': [0] * 8 + [1, 0],
        'truth': [0, 0, 0, 1, 1, 1, 1, 1, 0, 0], 'raw_title1': ['r'] * 10,
    })
    scores = [0.1, 0.2, 0.9, 0.1, 0.9, 0.9, 0.9, 0.9]
    rows, report = score_identifications(
        frame, ['feature'], members([scores]), truth_column='truth')
    point = report['operating_points']['fpr_5']
    metrics = point['external_ensemble']['test_metrics']
    assert [metrics[k] for k in ['tp', 'fp', 'fn', 'tn']] == [2, 1, 1, 4]
    assert metrics['fpr'] == pytest.approx(1 / 5)
    assert metrics['fnr'] == pytest.approx(1 / 3)
    assert report['n_engine_retained'] == 9
    assert report['n_scored'] == 8
    assert report['n_unscored_engine_retained'] == 1
    assert point['suspicious_fraction_among_scored'] == 3 / 8
    assert rows.loc[8:, 'fpr_5_suspicious'].isna().all()
    assert rows.loc[8:, 'trust_score'].isna().all()
    assert rows.q_value.tolist() == frame.q_value.tolist()
    json.dumps(report, allow_nan=False)


def test_decisions_use_member_votes_not_average_score():
    frame = pd.DataFrame({'feature': [1], 'q_value': [0.001], 'label': [0]})
    ensemble = members([[0.1], [0.9]])
    ensemble[0][1]['fpr_5']['error_threshold'] = 0.95
    ensemble[1][1]['fpr_5']['error_threshold'] = 0.2
    rows, report = score_identifications(frame, ['feature'], ensemble)
    assert rows.trust_score.iloc[0] == pytest.approx(0.5)
    assert rows.fpr_5_error_vote_fraction.iloc[0] == 0
    assert not rows.fpr_5_suspicious.iloc[0]
    ensemble[1][1]['fpr_5']['error_threshold'] = 0.05
    rows, _ = score_identifications(frame, ['feature'], ensemble)
    assert rows.fpr_5_error_vote_fraction.iloc[0] == 0.5
    assert rows.fpr_5_suspicious.iloc[0]  # Inclusive tie rule from cv_train.
    assert 'external_ensemble' not in report['operating_points']['fpr_5']


def test_missing_features_and_empty_scored_set():
    frame = pd.DataFrame({'feature': [1], 'q_value': [0.02]})
    with pytest.raises(ValueError, match='Missing required'):
        score_identifications(frame, ['missing'], members([[0.1]]))
    _, report = score_identifications(frame, ['feature'], members([[]]))
    assert report['operating_points']['fpr_5']['suspicious_fraction_among_scored'] is None
    json.dumps(report, allow_nan=False)


def test_unlabeled_extraction_is_explicit():
    from spectrum.psm_info import PSMInfo
    from workflows.flow_utils import _make_result_row_single

    psm = PSMInfo('PEPTIDEK', 2, [], 10, 500, 'run', 'HUMAN')
    with pytest.raises(ValueError, match='label_type'):
        _make_result_row_single(psm, {})
    psm._label_type = 'positive'
    row = _make_result_row_single(psm, {}, inference_mode=True)
    assert 'label' not in row
    assert row['label_type'] == 'unlabeled'


def test_batch_inference_propagates_without_truth(monkeypatch):
    import configparser
    from workflows import flow_utils
    from spectrum.psm_info import PSMInfo

    config = configparser.ConfigParser()
    config.read_dict({'general': {'inference_mode': 'true'}})
    psm = PSMInfo('PEPTIDEK', 2, [], 10, 500, 'run', 'HUMAN')
    monkeypatch.setattr(flow_utils.DIAData, 'load_from_file', lambda *a, **kw: object())
    monkeypatch.setattr(flow_utils, 'single_pair_work', lambda **kw: {'feature': 1.0})
    rows, n_errors = flow_utils.process_batch_single('unused', [(psm.to_dict(),)], config)
    assert n_errors == 0
    assert len(rows) == 1
    assert 'label' not in rows[0]


@pytest.fixture
def trained_summary(tmp_path):
    import lightgbm as lgb

    frame = pd.DataFrame({'feature': np.arange(20, dtype=float)})
    model = lgb.train({'objective': 'binary', 'verbosity': -1, 'num_threads': 1,
                       'min_data_in_leaf': 2},
                      lgb.Dataset(frame, label=[0] * 10 + [1] * 10), num_boost_round=2)
    path = tmp_path / 'tiny.fold0.txt'
    model.save_model(str(path))
    summary = {
        'metric_semantics': METRIC_SEMANTICS_VERSION,
        'positive_class': 'incorrect_identification',
        'model_paths': [str(path)],
        'experiment': {'feature_cols': ['feature']},
        'fold_metrics': [{'fold': 0, 'calibration_operating_points': {'fpr_5': {
            'metric_semantics': METRIC_SEMANTICS_VERSION,
            'positive_class': 'incorrect_identification',
            'threshold_source': 'this_model_outer_oof_fold',
            'error_threshold': 0.5, 'target_fpr': 0.05,
        }}}],
    }
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps(summary))
    return path


def test_cli_loads_real_model_without_labels(trained_summary, tmp_path):
    features = tmp_path / 'features.csv'
    pd.DataFrame({'feature': [1, 19], 'q_value': [0.001, 0.01]}).to_csv(features, index=False)
    output = tmp_path / 'output'
    args = ['--features', str(features), '--training-summary', str(trained_summary),
            '--output-dir', str(output)]
    assert main(args) == 0
    report = json.loads((output / 'scoring_summary.json').read_text())
    assert report['n_scored'] == 2
    assert report['provenance']['models'][0]['sha256']
    assert not (output / 'scoring_summary.json.PARTIAL_INCOMPLETE').exists()
    assert 'external_ensemble' not in report['operating_points']['fpr_5']
    rows = pd.read_csv(output / 'scored_identifications.csv')
    assert rows.trust_score.between(0, 1).all()
    assert 'label' not in rows
    features.with_suffix('.csv.PARTIAL_INCOMPLETE').touch()
    with pytest.raises(ValueError, match='incomplete feature extraction'):
        main(args)
    assert (output / 'scoring_summary.json.PARTIAL_INCOMPLETE').exists()


def test_csv_preserves_run_identity_and_numeric_missing_values(trained_summary, tmp_path):
    features = tmp_path / 'features.csv'
    features.write_text('feature,q_value,raw_title1,sequence\nNaN,0.01,001,PEPTIDEK\n,0.01,NA,PEPTIDEK\n')
    output = tmp_path / 'scores'
    assert main(['--features', str(features), '--training-summary', str(trained_summary),
                 '--output-dir', str(output)]) == 0
    rows = pd.read_csv(output / 'scored_identifications.csv', converters={'raw_title1': str})
    assert rows.raw_title1.tolist() == ['001', 'NA']
    assert rows.feature.isna().all()
    assert rows.trust_score.notna().all()
    assert not (output / 'scoring_summary.json.PARTIAL_INCOMPLETE').exists()


def test_reject_legacy_and_wrong_member_pairing(trained_summary):
    summary = json.loads(trained_summary.read_text())
    summary['fold_metrics'][0]['fold'] = 1
    trained_summary.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='identity mismatch'):
        load_ensemble(trained_summary)
    summary.pop('metric_semantics')
    trained_summary.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='Legacy'):
        load_ensemble(trained_summary)


@pytest.mark.parametrize(('engine', 'engine_type'), [('diann', '1'), ('pfind', '3')])
def test_cli_extraction_wiring_and_coverage(trained_summary, tmp_path, monkeypatch,
                                            engine, engine_type):
    from workflows.pair_flow import PairFlow
    from manager.light_result_manager import LightResultManager
    from spectrum.psm_info import PSMInfo
    from types import SimpleNamespace

    candidates = [PSMInfo('PEPTIDEK', 2, [], i, 500, 'run', 'HUMAN', q_value=0.01)
                  for i in range(3)]
    monkeypatch.setattr(LightResultManager, 'get_light_result_object',
                        lambda *a, **kw: SimpleNamespace(psm_info=candidates))

    def extract(flow):
        cfg = flow._config
        assert cfg.get('input', 'search_engine_type') == engine_type
        assert cfg.getboolean('general', 'inference_mode')
        assert not cfg.getboolean('general', 'filter_heavy_out_of_range')
        assert cfg.getint('general', 'feature_type') == 0
        path = Path(cfg.get('general', 'result_file'))
        pd.DataFrame({'feature': [1, 2], 'q_value': [0.001, 0.01],
                      'heavy_out_of_range': [0, 1]}).to_csv(path, index=False)
        Path(str(path) + '.modified_psm_audit.json').write_text(json.dumps({
            'n_input_psms': 3, 'n_output_psms': 2, 'n_dropped_psms': 1}))

    monkeypatch.setattr(PairFlow, 'run', extract)
    config = tmp_path / 'config.ini'
    config.write_text('[input]\nraw_num=1\n[general]\nlabeling=n15\n')
    source = tmp_path / 'engine_report'
    source.touch()
    output = tmp_path / 'output'
    assert main(['--extraction-config', str(config), '--engine', engine,
                 '--report', str(source), '--training-summary', str(trained_summary),
                 '--output-dir', str(output)]) == 0
    report = json.loads((output / 'scoring_summary.json').read_text())
    assert report['n_engine_retained'] == 3
    assert report['n_engine_retained_in_feature_table'] == 2
    assert report['n_scored'] == 1
    assert report['n_unscored_engine_retained'] == 2
    assert len(pd.read_csv(output / 'engine_identifications.csv')) == 3
    assert report['provenance']['engine_identifications']['sha256']


@pytest.mark.parametrize(('field', 'value'), [
    ('target_fpr', float('nan')), ('target_fpr', -0.01), ('target_fpr', 1),
    ('target_fpr', True), ('target_fpr', 0.1),
    ('error_threshold', -0.01), ('error_threshold', 1.1),
    ('error_threshold', float('inf')), ('error_threshold', True),
])
def test_reject_invalid_calibration(trained_summary, field, value):
    summary = json.loads(trained_summary.read_text())
    summary['fold_metrics'][0]['calibration_operating_points']['fpr_5'][field] = value
    trained_summary.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='calibration|disagrees'):
        load_ensemble(trained_summary)


def test_all_negative_cutoff_is_valid(trained_summary):
    summary = json.loads(trained_summary.read_text())
    summary['fold_metrics'][0]['calibration_operating_points']['fpr_5'][
        'error_threshold'] = float(np.nextafter(1., np.inf))
    trained_summary.write_text(json.dumps(summary))
    features, ensemble = load_ensemble(trained_summary)
    assert features == ['feature']
    assert ensemble[0][1]['fpr_5']['error_threshold'] > 1


def test_reject_overwriting_input_and_symlink_alias(trained_summary, tmp_path):
    features = tmp_path / 'scored_identifications.csv'
    original = 'feature,q_value\n1,0.01\n'
    features.write_text(original)
    args = ['--features', str(features), '--training-summary', str(trained_summary),
            '--output-dir', str(tmp_path)]
    with pytest.raises(ValueError, match='overwrite an input'):
        main(args)
    alias = tmp_path / 'alias.csv'
    alias.symlink_to(features)
    args[1] = str(alias)
    with pytest.raises(ValueError, match='overwrite an input'):
        main(args)
    assert features.read_text() == original


def test_partial_publication_is_marked(trained_summary, tmp_path, monkeypatch):
    from tools import score_identifications as scoring

    features = tmp_path / 'features.csv'
    features.write_text('feature,q_value\n1,0.01\n')
    output = tmp_path / 'output'
    output.mkdir()
    (output / 'scoring_summary.json').write_text('{"old": true}')
    replace = scoring.os.replace

    def fail_summary(source, destination):
        if Path(destination).name == 'scoring_summary.json':
            raise OSError('simulated publication failure')
        replace(source, destination)

    monkeypatch.setattr(scoring.os, 'replace', fail_summary)
    with pytest.raises(OSError, match='publication failure'):
        main(['--features', str(features), '--training-summary', str(trained_summary),
              '--output-dir', str(output)])
    assert (output / 'scoring_summary.json.PARTIAL_INCOMPLETE').exists()
    assert json.loads((output / 'scoring_summary.json').read_text()) == {'old': True}
    assert not list(output.glob('*.tmp'))


@pytest.mark.parametrize('column', ['feature', 'trust_score', 'fpr_5_suspicious'])
def test_reject_truth_feature_leakage_or_output_conflict(column):
    with pytest.raises(ValueError, match='truth column'):
        score_identifications(pd.DataFrame({'feature': [1], 'q_value': [0.01]}),
                              ['feature'], members([[0.1]]), truth_column=column)


def test_make_features_runs_real_scoring(trained_summary, tmp_path):
    features = tmp_path / 'feature table.csv'
    features.write_text('feature,q_value,independent_label\n1,0.01,0\n19,0.01,1\n')
    output = tmp_path / 'score output'
    result = subprocess.run([
        'make', '--no-print-directory', 'score-identifications', f'PY={sys.executable}',
        f'SCORE_FEATURES={features}', f'SCORE_TRAINING_SUMMARY={trained_summary}',
        f'SCORE_OUTPUT_DIR={output}', 'SCORE_NOMINAL_FDR=0.02',
        'SCORE_TRUTH_COLUMN=independent_label',
    ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / 'scoring_summary.json').read_text())
    assert report['nominal_fdr'] == 0.02
    assert report['n_scored'] == 2
    assert report['operating_points']['fpr_5']['external_ensemble']['test_metrics']['tp'] == 1


@pytest.mark.parametrize('engine', ['diann', 'pfind'])
def test_make_raw_command(engine):
    result = subprocess.run([
        'make', '--no-print-directory', '-n', f'score-{engine}', 'SCORE_REPORT=report',
        'SCORE_EXTRACTION_CONFIG=config.ini', 'SCORE_TRAINING_SUMMARY=summary.json',
    ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert f'--engine {engine}' in result.stdout
    assert f'--output-dir "runs/score-{engine}"' in result.stdout


def test_make_requires_inputs():
    result = subprocess.run([
        'make', '--no-print-directory', 'score-identifications', 'SCORE_TRAINING_SUMMARY=',
    ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'set SCORE_TRAINING_SUMMARY' in result.stderr
