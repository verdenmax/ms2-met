"""Safety and value-level checks for the SILAC fitting-only interventions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.test_counterfactual_mining import fixture
from tools import counterfactual_mining as mining
from tools import silac_negative_validation as study
from tools.spec_trainer.src import cv_train
from tools.spec_trainer.src.fit_policy import early_stopping_evaluator, fit_weights
from tools.spec_trainer.src.member_augmentation import validate_member_augmentation


def test_weights_use_real_fit_errors_and_keep_stored_correct_label_one():
    labels = np.array([1, 1, 1, 1, 0, 0, 0])
    synthetic = np.array([False]*5 + [True, True])
    weights, audit = fit_weights(labels, synthetic,
        {'fit_error_weight': 'balanced', 'synthetic_weight': .25}, {'type': 'lightgbm', 'params': {}})
    assert weights.tolist() == [1, 1, 1, 1, 4, 1, 1]
    assert labels.tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert audit['n_real_fit_correct'] == 4 and audit['n_real_fit_error'] == 1
    assert not audit['calibration_weighted'] and not audit['test_weighted']
    with pytest.raises(ValueError, match='implicit class'):
        fit_weights(labels, synthetic, {'fit_error_weight': 2},
                    {'type': 'lightgbm', 'params': {'scale_pos_weight': 2}})
    for value in (0, -1, float('nan')):
        with pytest.raises(ValueError):
            fit_weights(labels, synthetic, {'fit_error_weight': value}, {'type': 'lightgbm'})


def test_fnr_stopping_uses_canonical_error_positive_threshold():
    class Validation:
        def get_label(self):
            return np.array([1]*20 + [0, 0, 0, 0])
    # At FPR 5%, one correct ID is flagged; two of four errors are missed.
    trust = np.array([.1] + [.9]*19 + [.05, .08, .95, .99])
    metric, value, higher_is_better = early_stopping_evaluator('fnr_at_fpr5')(trust, Validation())
    assert metric == 'validation_fnr_at_fpr5' and value == .5 and not higher_is_better


@pytest.fixture(scope='module')
def reference_inputs(tmp_path_factory):
    return fixture(tmp_path_factory.mktemp('silac-reference'))


def member_rows(args):
    from tests.test_counterfactual_mining import prepare
    pool, _ = prepare(args)
    protocol = json.loads((args['reference_root']/'protocol.json').read_text())
    columns = protocol['feature_columns']['b_qds_neg20']
    legal, fit, roles, _, _ = mining.member_data(args['reference_root'], 0, 0, columns)
    train, test, _, _ = mining._fold_data(args['reference_root'], 0)
    real = pd.concat([train, test], ignore_index=True)
    blocked = real.loc[real[mining.SAMPLE].isin(roles.loc[roles.formal_role.isin(
        ['formal_valid', 'formal_calibration', 'formal_test']), mining.SAMPLE])]
    selected = pool.loc[pool.pool_eligible & pool.parent_real_sample_id.isin(fit[mining.SAMPLE])].drop_duplicates(mining.OBSERVATION)
    assert len(selected)
    return selected, fit, blocked, columns


@pytest.mark.parametrize('bad', ['parent_not_fit', 'wrong_parent', 'group_bridge', 'duplicate', 'confidence', 'positive'])
def test_rejects_leaked_or_invalid_silver_rows(reference_inputs, bad):
    selected, fit, blocked, columns = member_rows(reference_inputs)
    selected = selected.copy().reset_index(drop=True)
    validate_member_augmentation(selected, fit, blocked, columns)
    if bad == 'parent_not_fit': selected.loc[0, 'parent_real_sample_id'] = blocked.iloc[0][mining.SAMPLE]
    if bad == 'wrong_parent': selected.loc[0, 'parent_sequence'] = 'AAAAAAAAAR'
    if bad == 'group_bridge': selected.loc[0, 'sequence'] = blocked.iloc[0].sequence
    if bad == 'duplicate': selected = pd.concat([selected, selected.iloc[:1]])
    if bad == 'confidence': selected.loc[0, 'label_confidence'] = 'gold'
    if bad == 'positive': selected.loc[0, 'label'] = 1
    with pytest.raises(ValueError):
        validate_member_augmentation(selected, fit, blocked, columns)


def test_weight_and_stopping_bundles_change_only_declared_factor(reference_inputs, tmp_path):
    for name in ('weighting', 'early-stopping'):
        root = study.build_bundle(reference_inputs['reference_root'], tmp_path/name, study=name, bootstrap_reps=10)
        _, protocol = study.verify_bundle(root)
        assert len(protocol['jobs']) == 20
        cfgs = {job['arm']: yaml.safe_load((root/job['config']).read_text())
                for job in protocol['jobs'] if job['fold'] == 0}
        for cfg in cfgs.values():
            assert cfg['data'].get('member_fit_augmentation_files') is None
        key = 'fit_error_weight' if name == 'weighting' else 'early_stopping_metric'
        settings = []
        for cfg in cfgs.values():
            training = dict(cfg['training'])
            training.pop(key, None)
            settings.append(training)
        assert all(value == settings[0] for value in settings)
        artifact = root/'folds/fold_0/fit_neg20.csv'
        artifact.write_text(artifact.read_text()+'\n')
        with pytest.raises(ValueError, match='changed'):
            study.verify_bundle(root)


def test_mining_to_augmented_training_and_formal_report(reference_inputs, tmp_path, monkeypatch):
    pytest.importorskip('lightgbm')
    from tools.spec_trainer.src.models.lgb_model import LGBModel
    root = mining.audit_pool(**reference_inputs, output_root=tmp_path/'mining')
    # This tests actual parent-heldout miners, not fabricated candidate scores.
    original_scope = mining.candidate_scope
    def scope(*args):
        candidates, audit = original_scope(*args)
        if args[-2:] == (0, 0):
            candidates['selected_for_scoring'] = False
        return candidates, audit
    monkeypatch.setattr(mining, 'candidate_scope', scope)
    mining.mine(root)
    bundle = study.build_bundle(reference_inputs['reference_root'], tmp_path/'augmentation',
                                mining_root=root, bootstrap_reps=10)
    _, protocol = study.verify_bundle(bundle)
    fits = []
    original = LGBModel.fit
    def capture(self, x, y, vx, vy, **kwargs):
        fits.append(len(x))
        assert vx.precursor_light_max_int.lt(10).all()
        return original(self, x, y, vx, vy, **kwargs)
    monkeypatch.setattr(LGBModel, 'fit', capture)
    def run(command, **kwargs):
        cv_train.main(command[2:])
    monkeypatch.setattr(study.reference.subprocess, 'run', run)
    monkeypatch.setattr(cv_train, '_provenance', lambda args, *rest: {'config_sha256': study._sha256(Path(args.config))})
    study.reference.train_bundle(bundle, verifier=study.verify_bundle, job_validator=study.validate_job)
    result = study.summarize_bundle(bundle)
    assert len(fits) == 75
    assert result['metric_semantics'] == 'error_identification_positive_v1'
    assert result['analysis']['primary_comparison'] == 'hard_vs_random'
    json.dumps(result, allow_nan=False)
    for job in protocol['jobs']:
        scores = pd.read_csv(bundle/job['result_dir']/'training.cv.oof.csv')
        assert len(scores) == 160 and not scores.negative_source.str.startswith('synthetic').any()
    study.reference.train_bundle(bundle, verifier=study.verify_bundle, job_validator=study.validate_job)
    assert len(fits) == 75  # completed jobs are verified and reused
    job = next(j for j in protocol['jobs'] if j['fold'] == 0 and j['arm'] == 'hard')
    model = bundle/job['result_dir']/'models/cv.fold0.txt'
    model_bytes = model.read_bytes()
    model.write_bytes(model_bytes+b'\n')
    with pytest.raises(ValueError, match='artifacts changed'):
        study.validate_job(bundle, job)
    model.write_bytes(model_bytes)
    # Exercise actual weighted fitting and validation-FNR early stopping too.
    for name in ('weighting', 'early-stopping'):
        auxiliary = study.build_bundle(reference_inputs['reference_root'], tmp_path/name,
                                       study=name, bootstrap_reps=10)
        _, extra_protocol = study.verify_bundle(auxiliary)
        arm = 'qds_weighted' if name == 'weighting' else 'qds_fnr'
        job = next(j for j in extra_protocol['jobs'] if j['fold'] == 0 and j['arm'] == arm)
        cv_train.main(['--config', str(auxiliary/job['config']), '--name', name,
                       '--logpath', str(auxiliary/'test.log')])
        study.validate_job(auxiliary, job)
    bad = bundle/'training/fold_0/hard/training.cv.json'
    value = json.loads(bad.read_text())
    value['train_fold_metrics'][0]['member_fit_augmentation']['n_synthetic_fit'] += 1
    bad.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='frozen fitting'):
        study.validate_job(bundle, next(j for j in protocol['jobs'] if j['fold'] == 0 and j['arm'] == 'hard'))


def test_source_selection_is_explicit_and_does_not_mix_generators(reference_inputs, tmp_path):
    from tests.test_counterfactual_mining import prepare
    pool, _ = prepare(reference_inputs)
    cfg = mining.read_config(reference_inputs['config'])
    cfg['candidate_source'] = 'synthetic_kr_position_shuffle'
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    assert mining.read_config(path)['candidate_source'] == cfg['candidate_source']
    columns = json.loads((reference_inputs['reference_root']/'protocol.json').read_text())['feature_columns']['b_qds_neg20']
    legal, fit, _, _, _ = mining.member_data(reference_inputs['reference_root'], 0, 0, columns)
    scoped, _ = mining.candidate_scope(pool, fit, legal, cfg, 0, 0)
    assert not scoped.selected_for_scoring.any()  # fixture has only local candidates
    cfg['candidate_source'] = 'undeclared'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='candidate_source'):
        mining.read_config(path)


def test_weight_audit_recognizes_silver_rows_in_legacy_training_csvs(tmp_path):
    pytest.importorskip('lightgbm')
    from tests.test_cv_train import _toy_cfg, _toy_df
    from spectrum.psm_identity import peptide_group_id
    frame = _toy_df()
    synthetic = frame.label.eq(0) & (frame.index % 5 == 0)
    frame['negative_source'] = np.where(synthetic, 'synthetic_composition_shuffle', 'real')
    frame['query_id'] = [f'q{i}' if s else '' for i, s in enumerate(synthetic)]
    frame['parent_id'] = np.where(synthetic, 'parent_'+frame.sequence, '')
    frame['peptide_group_id'] = frame.sequence.map(peptide_group_id)
    cfg = _toy_cfg(tmp_path)
    cfg['training'].update(fit_error_weight='balanced', num_boost_round=2, early_stopping_rounds=1)
    cfg['model']['params']['num_threads'] = 1
    features = ['all_p75', 'precursor_pearson']
    _, metrics, _ = cv_train.assemble_oof(frame, frame[features], frame.label, frame.sequence,
                                         cfg, features, str(tmp_path/'model'))
    for member in metrics:
        policy = member['fit_policy']
        assert policy['n_synthetic_fit'] > 0
        assert policy['n_real_fit_error'] + policy['n_synthetic_fit'] == member['split_counts']['train']['n_error']
        assert policy['error_weight'] == policy['n_real_fit_correct']/policy['n_real_fit_error']
