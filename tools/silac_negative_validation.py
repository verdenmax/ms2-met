"""Frozen SILAC studies: paired synthetic augmentation, fit weights, stopping rule.

Build never fits a model. Each study changes one declared factor and uses the
same real q01 validation/calibration/test populations and real neg20 fit pool.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import yaml

from tools import counterfactual_mining as mining
from tools import fragment_structure_neg20 as neg20
from tools import fragment_structure_validation as reference
from tools.fragment_reliability_ablation import _reference_protocol
from tools.counterfactual_effectiveness import (
    _atomic_csv, _atomic_json, _load_pooled_predictions, _model_metrics,
    _provenance, _sha256, verify_effectiveness_bundle,
)
from tools.spec_trainer.src.fit_policy import fit_weights
from tools.spec_trainer.src.member_augmentation import validate_member_augmentation

SCHEMA = 'silac_negative_validation_v1'
SEMANTICS = reference.SEMANTICS
SAMPLE, GROUP, OUTER = reference.SAMPLE, reference.GROUP, reference.OUTER
DESIGNS = {
    'augmentation': {
        'arms': {'real': 'b_qds_neg20', 'random': 'b_qds_neg20', 'hard': 'b_qds_neg20'},
        'contrasts': {'hard_vs_random': {'random': -1, 'hard': 1},
                      'random_vs_real': {'real': -1, 'random': 1},
                      'hard_vs_real': {'real': -1, 'hard': 1}},
        'primary': 'hard_vs_random',
    },
    'weighting': {
        'arms': {'b_unweighted': 'b_neg20', 'qds_unweighted': 'b_qds_neg20',
                 'b_weighted': 'b_neg20', 'qds_weighted': 'b_qds_neg20'},
        'contrasts': {'qds_weight_effect': {'qds_unweighted': -1, 'qds_weighted': 1},
                      'b_weight_effect': {'b_unweighted': -1, 'b_weighted': 1},
                      'qds_effect_unweighted': {'b_unweighted': -1, 'qds_unweighted': 1},
                      'qds_effect_weighted': {'b_weighted': -1, 'qds_weighted': 1}},
        'primary': 'qds_weight_effect',
    },
    'early-stopping': {
        'arms': {'b_auc': 'b_neg20', 'qds_auc': 'b_qds_neg20',
                 'b_fnr': 'b_neg20', 'qds_fnr': 'b_qds_neg20'},
        'contrasts': {'qds_stopping_effect': {'qds_auc': -1, 'qds_fnr': 1},
                      'b_stopping_effect': {'b_auc': -1, 'b_fnr': 1}},
        'primary': 'qds_stopping_effect',
    },
}


def code_hashes():
    files = set(mining.code_hashes()) | {'tools/silac_negative_validation.py'}
    return {name: _sha256(reference.PROJECT/name) for name in sorted(files)}


def _mined_selections(root, protocol, pool, fold, member):
    folder = root/'members'/f'fold_{fold}_member_{member}'
    mining._verify_seal(folder, 'complete.json')
    audit = json.loads((folder/'audit.json').read_text())
    if (audit['snapshot_sha256'] != _sha256(root/'audit_checksums.json')
            or (audit['outer_fold'], audit['member']) != (fold, member)):
        raise ValueError('mined member belongs to another snapshot or split')
    predictions = pd.read_csv(folder/'mining_predictions.csv', float_precision='round_trip')
    selected = pd.read_csv(folder/'selected_candidates.csv', float_precision='round_trip')
    expected = mining.paired_selection(predictions, protocol['settings']['seed'], fold, member)
    keys = ['arm', SAMPLE, mining.OBSERVATION, 'query_id']
    if not selected[keys].reset_index(drop=True).equals(expected[keys].reset_index(drop=True)):
        raise ValueError('selected candidates do not reproduce the frozen paired selection')
    scores = pd.to_numeric(predictions.trust_score, errors='raise')
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError('invalid mining scores')
    choices = {}
    for arm in ('random', 'hard'):
        ids = selected.loc[selected.arm.eq(arm), SAMPLE]
        if len(ids) != audit['n_pairs'] or ids.duplicated().any() or not ids.isin(pool[SAMPLE]).all():
            raise ValueError('invalid selected candidate membership or budget')
        rows = pool.set_index(SAMPLE).loc[ids].reset_index()
        if not rows.pool_eligible.all():
            raise ValueError('selected candidates failed pool eligibility')
        if not rows.negative_source.eq(protocol['settings']['candidate_source']).all():
            raise ValueError('selected candidates differ from declared generator')
        choices[arm] = rows
    return choices, audit


def build_bundle(reference_root, output_root, *, study='augmentation', mining_root=None,
                 bootstrap_reps=1000, error_weight='balanced', synthetic_weight=1.0):
    root, source = Path(output_root).resolve(), Path(reference_root).resolve()
    if study not in DESIGNS:
        raise ValueError(f'unknown study: {study}')
    if root.exists():
        raise FileExistsError(f'output exists: {root}')
    if root.is_relative_to(source):
        raise ValueError('output must be separate from the frozen reference')
    if isinstance(bootstrap_reps, bool) or int(bootstrap_reps) != bootstrap_reps or bootstrap_reps < 1:
        raise ValueError('bootstrap_reps must be a positive integer')
    verified, old = _reference_protocol(source)
    design = DESIGNS[study]
    columns = {arm: old['feature_columns'][template] for arm, template in design['arms'].items()}
    sources = {'reference_checksums': _provenance(source/'artifact_checksums.json')}
    mp, pool, mined = None, None, None
    if study == 'augmentation':
        if mining_root is None:
            raise ValueError('augmentation requires a complete mining snapshot')
        mined = Path(mining_root).resolve()
        if root.is_relative_to(mined):
            raise ValueError('output must be separate from the mining snapshot')
        mp = mining.verify_snapshot(mined)
        if mp['scope'] == 'preflight_only' or Path(mp['reference_root']).resolve() != source:
            raise ValueError('mining must use the same formal neg20 reference')
        pool = pd.read_csv(mined/'candidate_pool.csv', float_precision='round_trip')
        if pool[SAMPLE].duplicated().any():
            raise ValueError('duplicate mining pool identities')
        sources['mining_checksums'] = _provenance(mined/'audit_checksums.json')
        for fold in range(5):
            for member in range(5):
                sources[f'mining_{fold}_{member}'] = _provenance(
                    mined/'members'/f'fold_{fold}_member_{member}'/'complete.json')
    analysis = {**old['analysis'], 'bootstrap_reps': int(bootstrap_reps),
                'bootstrap_seed': 20261004, 'primary_comparison': design['primary']}
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{root.name}.build.', dir=root.parent))
    initial_code = code_hashes()
    try:
        for name in ('cohort.csv', 'outer_fold_manifest.csv', 'source_outer_fold_manifest.csv', 'neg20_pool.csv'):
            shutil.copyfile(source/name, stage/name)
        jobs, audits, budget_rows = [], {}, []
        for fold in range(5):
            folder = Path('folds')/f'fold_{fold}'
            (stage/folder).mkdir(parents=True)
            for name in ('train_real_q01.csv', 'test_real_q01.csv', 'fit_neg20.csv'):
                shutil.copyfile(source/folder/name, stage/folder/name)
            train, test, extra, _ = mining._fold_data(source, fold)
            all_real = pd.concat([train, test], ignore_index=True)
            member_inputs = []
            for member in range(5):
                legal, fit, roles, _, _ = mining.member_data(source, fold, member, old['feature_columns']['b_qds_neg20'])
                blocked_ids = roles.loc[roles.formal_role.isin(['formal_valid', 'formal_calibration', 'formal_test']), SAMPLE]
                blocked = all_real.loc[all_real[SAMPLE].isin(blocked_ids)]
                choices = {}
                if mined is not None:
                    choices, audit = _mined_selections(mined, mp, pool, fold, member)
                    stored_roles = pd.read_csv(mined/'members'/f'fold_{fold}_member_{member}'/'formal_membership.csv')
                    if not roles.equals(stored_roles):
                        raise ValueError('mining formal membership differs from frozen reference')
                    budget_rows.append({'fold': fold, 'member': member, 'n_pairs': audit['n_pairs'],
                        'n_same_candidate': audit['n_same_candidate'], 'same_candidate_fraction': audit['same_candidate_fraction']})
                    for arm, rows in choices.items():
                        validate_member_augmentation(rows, fit, blocked, columns[arm])
                        path = folder/f'{arm}_member_{member}.csv'
                        _atomic_csv(stage/path, rows)
                _atomic_csv(stage/folder/f'membership_{member}.csv', roles)
                member_inputs.append((legal, fit, blocked, choices))
            for arm, template_arm in design['arms'].items():
                cfg = yaml.safe_load((source/'configs'/f'fold_{fold}'/f'{template_arm}.yaml').read_text())
                cfg = copy.deepcopy(cfg)
                if cfg['model']['type'] != 'lightgbm':
                    raise ValueError('SILAC fitting intervention studies require LightGBM')
                if (cfg['data'].get('member_fit_augmentation_files') is not None
                        or cfg['training'].get('fit_error_weight', 1) != 1
                        or cfg['training'].get('synthetic_weight', 1) != 1
                        or cfg['training'].get('early_stopping_metric', 'configured') != 'configured'):
                    raise ValueError('reference already contains a new intervention')
                cfg['data'].update(train_files=[str(root/folder/'train_real_q01.csv')],
                    test_files=[str(root/folder/'test_real_q01.csv')],
                    fit_augmentation_files=[str(root/folder/'fit_neg20.csv')])
                if study == 'augmentation' and arm != 'real':
                    cfg['data']['member_fit_augmentation_files'] = {
                        m: [str(root/folder/f'{arm}_member_{m}.csv')] for m in range(5)}
                    cfg['training']['synthetic_weight'] = synthetic_weight
                if study == 'weighting' and arm.endswith('_weighted'):
                    cfg['training']['fit_error_weight'] = error_weight
                if study == 'early-stopping':
                    cfg['training']['early_stopping_metric'] = 'fnr_at_fpr5' if arm.endswith('_fnr') else 'auc'
                reference._validate_inner(train, cfg)
                member_audits = neg20.member_augmentation_audits(train, extra, cfg)
                expected = []
                for m, (legal, fit, blocked, choices) in enumerate(member_inputs):
                    selected = choices.get(arm)
                    synthetic_audit = None if selected is None else validate_member_augmentation(selected, fit, blocked, columns[arm])
                    labels = legal.label if selected is None or selected.empty else pd.concat([legal.label, selected.label], ignore_index=True)
                    _, policy = fit_weights(labels, np.arange(len(labels)) >= len(legal), cfg['training'], cfg['model'])
                    expected.append({'fit_augmentation': {k: v for k, v in member_audits[m].items() if k != 'member'},
                        'member_fit_augmentation': synthetic_audit, 'fit_policy': policy,
                        'early_stopping_metric': cfg['training'].get('early_stopping_metric', 'configured')})
                directory = Path('training')/f'fold_{fold}'/arm
                cfg['output'] = {'model_path': str(root/directory/'models/cv.txt'),
                                 'result_path': str(root/directory/'training.cv.json')}
                cfg['structure_validation_contract'] = {'schema': SCHEMA, 'study': study,
                    'arm': arm, 'shared_inner_protocol': True, 'is_independent_confirmation': False}
                relative = Path('configs')/f'fold_{fold}'/f'{arm}.yaml'
                (stage/relative).parent.mkdir(parents=True, exist_ok=True)
                (stage/relative).write_text(yaml.safe_dump(cfg, sort_keys=False))
                jobs.append({'fold': fold, 'arm': arm, 'config': str(relative), 'result_dir': str(directory)})
                audits[f'{fold}/{arm}'] = expected
        if mined is not None and not sum(row['n_pairs'] for row in budget_rows):
            raise ValueError('no eligible paired candidates; cannot evaluate synthetic augmentation')
        for item in sources.values():
            if _sha256(Path(item['path'])) != item['sha256']:
                raise ValueError('input changed during build')
        _reference_protocol(source)
        if mined is not None:
            mining.verify_snapshot(mined)
        if code_hashes() != initial_code:
            raise ValueError('code changed during build')
        _atomic_json(stage/'fit_audit.json', {'members': audits, 'paired_budgets': budget_rows})
        _atomic_json(stage/'protocol.json', {**SEMANTICS, 'schema': SCHEMA, 'study': study,
            'arms': design['arms'], 'feature_columns': columns, 'contrasts': design['contrasts'],
            'jobs': jobs, 'analysis': analysis, 'sources': sources, 'reference_root': str(source),
            'mining_root': str(mined) if mined else None, 'reference_verification': verified,
            'options': {'error_weight': error_weight, 'synthetic_weight': synthetic_weight},
            'code_sha256': initial_code, 'is_independent_confirmation': False})
        _atomic_json(stage/'artifact_checksums.json', {'algorithm': 'sha256', 'artifacts': {
            str(p.relative_to(stage)): _sha256(p) for p in sorted(stage.rglob('*')) if p.is_file()}})
        _atomic_json(stage/'bundle_status.json', {**SEMANTICS, 'schema': SCHEMA, 'status': 'prepared'})
        os.replace(stage, root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return root


def verify_bundle(root):
    root = Path(root).resolve()
    verified = verify_effectiveness_bundle(root)
    protocol = json.loads((root/'protocol.json').read_text())
    if (protocol.get('schema') != SCHEMA or protocol.get('study') not in DESIGNS
            or protocol['arms'] != DESIGNS[protocol['study']]['arms']):
        raise ValueError('incompatible SILAC study protocol')
    if protocol['code_sha256'] != code_hashes():
        raise ValueError('implementation changed since freeze; choose a new output root')
    return verified, protocol


def validate_job(root, job):
    root = Path(root)
    reference._validate_completed_job(root, job)
    result = json.loads((root/job['result_dir']/'training.cv.json').read_text())
    expected = json.loads((root/'fit_audit.json').read_text())['members'][f'{job["fold"]}/{job["arm"]}']
    for member, audit in zip(result['train_fold_metrics'], expected, strict=True):
        if any(member.get(key) != value for key, value in audit.items()):
            raise ValueError('completed job did not use the frozen fitting rows/policy')


def summarize_bundle(root):
    root = Path(root).resolve()
    verified, protocol = verify_bundle(root)
    for job in protocol['jobs']:
        validate_job(root, job)
    arms = protocol['arms']
    pooled = _load_pooled_predictions(root, 5, models=arms)
    expected = pd.read_csv(root/'outer_fold_manifest.csv')
    keys = [SAMPLE, GROUP, OUTER, 'label', 'sequence']
    if not pooled[keys].sort_values(SAMPLE).reset_index(drop=True).equals(expected[keys].sort_values(SAMPLE).reset_index(drop=True)):
        raise ValueError('pooled predictions changed the frozen real test population')
    models = {arm: _model_metrics(pooled, arm) for arm in arms}
    comparisons, transitions = neg20.paired_analysis(pooled, protocol['analysis'], arms=arms, contrasts=protocol['contrasts'])
    rows = []
    for arm, model in models.items():
        point = model['operating_points']['fpr_5']['external_ensemble']['test_metrics']
        rows.append({'arm': arm, **{k: v for k, v in model.items() if k != 'operating_points'},
            **{k: point[k] for k in ('tp', 'fp', 'fn', 'tn', 'fpr', 'fnr', 'n_actual_correct', 'n_actual_error')}})
    for name, table in [('summary.csv', pd.DataFrame(rows)), ('pooled_test_predictions.csv', pooled),
                        ('paired_comparisons.csv', comparisons), ('transitions.csv', transitions)]:
        for k, v in SEMANTICS.items():
            table[k] = v
        _atomic_csv(root/name, table)
    summary = {**SEMANTICS, 'schema': SCHEMA, 'study': protocol['study'], 'models': models,
        'comparisons': comparisons.to_dict(orient='records'), 'analysis': protocol['analysis'],
        'paired_budgets': json.loads((root/'fit_audit.json').read_text())['paired_budgets'],
        'bundle_verification': verified, 'is_independent_confirmation': False,
        'bootstrap_note': 'paired class-stratified frozen-group resampling, no retraining; exploratory intervals unadjusted',
        'interpretation': 'Only real held-out identifications are evaluated. Synthetic labels are silver fitting hypotheses. '
            'FPR names denote calibration targets, not guaranteed external rates. Development evidence needs untouched confirmation.'}
    lines = ['# SILAC 冻结负样本实验', '', f'实验：`{protocol["study"]}`；主比较：`{protocol["analysis"]["primary_comparison"]}`。', '',
        '测试仅使用冻结的真实 q01 样本。FPR5 是校准目标；下表同时报告实际测试 FPR。', '',
        '| 训练臂 | ROC-AUC | 错误 PR-AUC | FP | FN | 实际 FPR | FNR |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["arm"]} | {r["roc_auc"]:.4f} | {r["error_pr_auc"]:.4f} | {r["fp"]} | {r["fn"]} | {r["fpr"]:.3%} | {r["fnr"]:.3%} |')
    lines += ['', '配对区间、两方向 FN/FP 迁移见 `paired_comparisons.csv` 和 `transitions.csv`。',
        '合成负样本是 silver 标签；成员/折不是独立重复，当前数据已用于开发，不能作为独立确认。', '']
    (root/'report.md').write_text('\n'.join(lines))
    _atomic_json(root/'summary.json', summary)
    _atomic_json(root/'bundle_status.json', {**SEMANTICS, 'schema': SCHEMA, 'status': 'complete'})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'verify', 'train', 'summarize', 'run'])
    parser.add_argument('--study', choices=DESIGNS, default='augmentation')
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--mining-root', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--bootstrap-reps', type=int, default=1000)
    parser.add_argument('--error-weight', default='balanced')
    parser.add_argument('--synthetic-weight', type=float, default=1.0)
    args = parser.parse_args(argv)
    root = args.output_root.resolve()
    error_weight = args.error_weight if args.error_weight == 'balanced' else float(args.error_weight)
    if args.command in ('build', 'run'):
        if args.command == 'run' and root.exists():
            _, old = verify_bundle(root)
            if (old['study'] != args.study or Path(old['reference_root']) != args.reference_root.resolve()
                    or old['analysis']['bootstrap_reps'] != args.bootstrap_reps
                    or old['options'] != {'error_weight': error_weight, 'synthetic_weight': args.synthetic_weight}
                    or old['mining_root'] != (str(args.mining_root.resolve()) if args.study == 'augmentation' and args.mining_root else None)):
                raise ValueError('resume arguments differ from frozen study')
        else:
            build_bundle(args.reference_root, root, study=args.study, mining_root=args.mining_root,
                bootstrap_reps=args.bootstrap_reps, error_weight=error_weight, synthetic_weight=args.synthetic_weight)
    if args.command == 'verify':
        print(verify_bundle(root)[0])
    if args.command in ('run', 'train'):
        reference.train_bundle(root, verifier=verify_bundle, job_validator=validate_job)
    if args.command in ('run', 'summarize'):
        summarize_bundle(root)
    print(f'{args.command} complete: {root}', flush=True)


if __name__ == '__main__':
    main()
