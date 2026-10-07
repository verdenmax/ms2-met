"""Public augmentation holdout and external-oracle evaluation contracts."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from tools.spec_trainer.src import cv_train


requires_lgb = pytest.mark.skipif(
    importlib.util.find_spec('lightgbm') is None, reason='lightgbm not installed')


def _frozen_inputs(tmp_path):
    n_rows = 24
    train = pd.DataFrame({
        'experiment_sample_id': [f'real-{i}' for i in range(n_rows)],
        'leakage_group_id': [f'group-{i}' for i in range(n_rows)],
        'peptide_group_id': [f'family-{i}' for i in range(n_rows)],
        'sequence': [f'PEP{i}K' for i in range(n_rows)],
        'label': [1, 0] * (n_rows // 2),
        'q_value': .005,
        'all_p75': np.tile([.8, .2], n_rows // 2),
    })
    external = train.iloc[:4].copy().reset_index(drop=True)
    for column in ('experiment_sample_id', 'leakage_group_id',
                   'peptide_group_id', 'sequence'):
        external[column] = 'EXT' + external[column]
    folds = np.arange(n_rows) % 3
    masks = {member: folds == (member + 1) % 3 for member in range(3)}
    selected = {}
    for member in range(3):
        parent = train.loc[(folds == (member + 2) % 3) & train.label.eq(1)].iloc[0]
        selected[member] = pd.DataFrame([{
            **parent.to_dict(), 'label': 0,
            'experiment_sample_id': f'silver-{member}',
            'query_id': f'query-{member}', 'parent_id': parent.peptide_group_id,
            'parent_real_sample_id': parent.experiment_sample_id,
            'parent_observation_id': f'observation-{member}',
            'parent_sequence': parent.sequence, 'sequence': f'CAND{member}R',
            'label_confidence': 'silver_generated_not_independent_truth',
            'negative_source': 'synthetic_local_mass_gap',
        }])
    cfg = {
        'data': {'group_col': 'leakage_group_id', 'frozen_group_graph': True},
        'training': {'cv_folds': 3, 'num_boost_round': 2,
                     'early_stopping_rounds': 1},
        'model': {'type': 'lightgbm', 'params': {
            'objective': 'binary', 'metric': 'auc', 'num_threads': 1,
            'min_data_in_leaf': 1, 'num_leaves': 3, 'verbosity': -1}},
    }
    args = dict(df=train, X=train[['all_p75']], y=train.label,
                groups=train.leakage_group_id, cfg=cfg, feature_cols=['all_p75'],
                model_prefix=str(tmp_path/'model'), predefined_fold_ids=folds,
                predefined_inner_valid=masks, member_fit_augmentation=selected,
                external_test=external)
    return train, external, args


@requires_lgb
@pytest.mark.parametrize('collision', ['sample', 'group', 'normalized_group', 'sequence', 'family'])
@pytest.mark.parametrize('empty_pool', [False, True])
def test_member_api_rejects_full_real_holdout_overlap_before_fitting(
        tmp_path, monkeypatch, collision, empty_pool):
    from tools.spec_trainer.src.models.model_manager import ModelManager

    train, external, args = _frozen_inputs(tmp_path)
    if empty_pool:
        args['member_fit_augmentation'] = {
            member: rows.iloc[:0] for member, rows in args['member_fit_augmentation'].items()}
    # Deliberately overlap a real row never selected as a candidate parent.
    unselected = train.iloc[-1]
    column = {'sample': 'experiment_sample_id', 'group': 'leakage_group_id',
              'normalized_group': 'leakage_group_id',
              'sequence': 'sequence', 'family': 'peptide_group_id'}[collision]
    external.loc[0, column] = unselected[column]
    if collision == 'normalized_group':
        external.loc[0, column] += ' '

    def forbidden_fit(*args, **kwargs):
        pytest.fail('invalid full holdout was accepted until model creation')

    monkeypatch.setattr(ModelManager, 'create', forbidden_fit)
    with pytest.raises(ValueError, match='sample IDs|external test groups|groups split'):
        cv_train.assemble_oof(**args)
    assert not list(tmp_path.glob('model*'))


def _real_extra(train):
    extra = train.iloc[[1, 3]].copy().reset_index(drop=True)
    extra['experiment_sample_id'] = ['extra-0', 'extra-1']
    extra['negative_source'] = 'real_entrapment_neg20'
    extra['q_value'] = .15
    return extra


@requires_lgb
@pytest.mark.parametrize('augmentation', ['member_silver', 'real_neg20'])
def test_augmentation_api_rejects_empty_external_before_fitting(
        tmp_path, monkeypatch, augmentation):
    from tools.spec_trainer.src.models.model_manager import ModelManager

    train, external, args = _frozen_inputs(tmp_path)
    args['external_test'] = external.iloc[:0]
    if augmentation == 'real_neg20':
        args.update(member_fit_augmentation=None, fit_augmentation=_real_extra(train))

    def forbidden_fit(*args, **kwargs):
        pytest.fail('empty external holdout was accepted until model creation')

    monkeypatch.setattr(ModelManager, 'create', forbidden_fit)
    with pytest.raises(ValueError, match='nonempty real external test'):
        cv_train.assemble_oof(**args)
    assert not list(tmp_path.glob('model*'))


@requires_lgb
def test_neg20_api_checks_actual_external_and_requires_it(tmp_path):
    train, external, args = _frozen_inputs(tmp_path)
    extra = _real_extra(train)
    args.update(member_fit_augmentation=None, fit_augmentation=extra)
    with pytest.raises(ValueError, match='requires the real external test'):
        cv_train.assemble_oof(**{**args, 'external_test': None})
    # A new extra row bridges to the test only through its family ID, while
    # its sample ID, frozen group and sequence are otherwise disjoint.
    extra.loc[0, 'sequence'] = 'EXTRAONLYR'
    extra.loc[0, 'leakage_group_id'] = 'extra-only-group'
    extra.loc[0, 'peptide_group_id'] = external.iloc[0].peptide_group_id
    with pytest.raises(ValueError, match='groups split'):
        cv_train.assemble_oof(**args)
    assert not list(tmp_path.glob('model*'))


@requires_lgb
@pytest.mark.parametrize('external_class', [None, 0, 1])
def test_member_and_neg20_api_accepts_train_group_sharing(tmp_path, external_class):
    train, external, args = _frozen_inputs(tmp_path)
    if external_class is not None:
        args['external_test'] = external.loc[external.label.eq(external_class)]
    extra = _real_extra(train)
    scores, metrics, paths = cv_train.assemble_oof(**args, fit_augmentation=extra)
    assert np.isfinite(scores).all()
    assert len(paths) == 3
    assert all(m['member_fit_augmentation']['n_synthetic_fit'] == 1 for m in metrics)
    # Extra rows belong to training groups and enter only the fitting member;
    # other members exclude them from their validation/calibration groups.
    assert sum(m['fit_augmentation']['n_actual_error'] for m in metrics) == len(extra)


def test_cross_test_oracle_is_nested_and_locked_confusion_keeps_error_positive(monkeypatch):
    labels = np.array([1, 1, 1, 1, 0, 0, 0])
    scores = np.array([.2, .9, .8, .7, .1, .9, .8])
    monkeypatch.setattr(cv_train, '_predict_members', lambda *_: [scores] * 3)
    calibration = [{'calibration_operating_points': {
        'fpr_5': {'error_threshold': .5, 'target_fpr': .05}}} for _ in range(3)]
    _, members, aggregate = cv_train.evaluate_cross_test(
        ['m0', 'm1', 'm2'], np.empty((7, 1)), labels, fold_metrics=calibration)
    locked = aggregate['locked_operating_points']['fpr_5']['test_metrics']
    assert (locked['tp'], locked['fp'], locked['fn'], locked['tn']) == (1, 1, 2, 3)
    assert locked['fpr'] == .25
    assert locked['fnr'] == pytest.approx(2/3)
    assert locked['positive_class'] == 'incorrect_identification'
    assert locked['metric_semantics'] == 'error_identification_positive_v1'
    for result in [*members, aggregate]:
        oracle = result['retrospective_test_working_points']
        assert oracle['oracle'] is True and oracle['deployable'] is False
        assert oracle['threshold_source'] == 'external_test_labels'
        assert not any('oracle' in key for key in result)
    retrospective = members[0]['retrospective_test_working_points']['working_points']['fpr_5']
    assert (retrospective['fp'], retrospective['fn']) == (0, 2)
    assert retrospective['fpr'] == 0
    assert retrospective['fnr'] == pytest.approx(2/3)
