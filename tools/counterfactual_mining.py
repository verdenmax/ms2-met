"""Frozen-member, cross-fitted mining manifests; no final augmentation training.

Generated IDs remain silver hypotheses. Scores are used only to order candidates
from the same parent observation, never to declare them experimentally false.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
from functools import lru_cache
import json
from importlib.metadata import version, PackageNotFoundError
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import yaml

from tools import counterfactual_pool as pool_tools
from tools import fragment_structure_validation as reference
from tools.extraction_integrity import reject_partial_extraction
from tools.counterfactual_effectiveness import _atomic_csv, _atomic_json, _digest, _provenance, _sha256
from tools.fragment_reliability_ablation import _reference_protocol
from tools.spec_trainer.src.cv_core import make_cv_splits, as_error_detection
from tools.spec_trainer.src.cv_train import (
    _configured_predefined_protocol, _predefined_cv_splits,
    _predefined_inner_split, _inner_split, select_fit_augmentation,
)

SCHEMA = 'counterfactual_member_mining_v1'
SAMPLE, GROUP, OUTER, SEMANTICS = reference.SAMPLE, reference.GROUP, reference.OUTER, reference.SEMANTICS
OBSERVATION = pool_tools.OBSERVATION
GATE_COLUMNS = ['precursor_weak_max_int', 'ms2_charge_paired_ion_count']
IDENTITY_COLUMNS = [SAMPLE, 'query_id', 'parent_id', OBSERVATION, 'parent_real_sample_id',
                    GROUP, 'sequence', 'parent_sequence', 'charge', 'raw_title1', 'rt',
                    'precursor_mz', 'negative_source', 'label', 'label_confidence']
CONFIG_KEYS = {'schema', 'seed', 'mining_folds', 'high_signal_quantile',
               'max_parent_groups', 'valid_size', 'num_boost_round',
               'early_stopping_rounds', 'num_threads'}


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if (not isinstance(cfg, dict) or not CONFIG_KEYS <= set(cfg)
            or set(cfg) - CONFIG_KEYS - {'candidate_source'} or cfg['schema'] != SCHEMA):
        raise ValueError(f'mining config requires {sorted(CONFIG_KEYS)} and optional candidate_source')
    cfg.setdefault('candidate_source', pool_tools.SOURCE_LOCAL)
    if cfg['candidate_source'] not in pool_tools.SYNTHETIC_SOURCES:
        raise ValueError('candidate_source must be one of the declared C/K/L synthetic sources')
    for key in ('seed', 'mining_folds', 'max_parent_groups', 'num_boost_round',
                'early_stopping_rounds', 'num_threads'):
        if type(cfg[key]) is not int or cfg[key] < (0 if key in ('seed', 'max_parent_groups') else 1):
            raise ValueError(f'invalid {key}')
    if (cfg['mining_folds'] < 2 or not 0 <= cfg['high_signal_quantile'] <= 1
            or not 0 < cfg['valid_size'] < .5):
        raise ValueError('invalid mining folds, gate quantile or validation fraction')
    return cfg


def code_hashes():
    paths = {name: reference.PROJECT/name for name in reference.CODE_FILES}
    paths.update({f'tools/{p.name}': p for p in (Path(__file__), Path(pool_tools.__file__))})
    # Include the reused graph/reference checks as well as model implementation.
    for name in ('tools/counterfactual_negatives.py', 'tools/fragment_structure_neg20.py',
                 'tools/fragment_reliability_ablation.py',
                 'tools/spec_trainer/src/models/lgb_model.py'):
        paths[name] = reference.PROJECT/name
    return {name: _sha256(path) for name, path in sorted(paths.items())}


def runtime_versions():
    result = {}
    for package in ('numpy', 'pandas', 'scikit-learn', 'lightgbm'):
        try: result[package] = version(package)
        except PackageNotFoundError: result[package] = None
    return result


def _seal(folder, name):
    files = {str(p.relative_to(folder)): _sha256(p) for p in sorted(folder.rglob('*'))
             if p.is_file() and p.name != name}
    _atomic_json(folder/name, {'schema': SCHEMA, **SEMANTICS, 'artifacts': files})


def _verify_seal(folder, name):
    seal = json.loads((folder/name).read_text())
    if seal.get('schema') != SCHEMA or any(seal.get(k) != v for k, v in SEMANTICS.items()):
        raise ValueError('incompatible mining artifact semantics/schema')
    required = ({'preflight_member_summary.csv', 'preflight_status.json',
                 *[f'preflight_members/fold_{i}_member_{j}.csv' for i in range(5) for j in range(5)]}
                if name == 'preflight_checksums.json' else
                {'protocol.json', 'candidate_pool.csv', 'quality_audit.json',
                 'quality_report.md', 'quality_counts.csv', 'quality_distributions.csv'}
                if name == 'audit_checksums.json' else
                {'audit.json', 'formal_membership.csv', 'candidate_membership.csv',
                 'mining_membership.csv', 'mining_predictions.csv', 'selected_candidates.csv'})
    if required-set(seal['artifacts']):
        raise ValueError('incomplete mining artifact checksum coverage')
    for rel, sha in seal['artifacts'].items():
        path = (folder/rel).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or _sha256(path) != sha:
            raise ValueError(f'mining artifact changed or missing: {rel}')
    if name == 'complete.json':
        audit = json.loads((folder/'audit.json').read_text())
        models = {f'miner_{item["mining_fold"]}.txt' for item in audit['miners']}
        if models-set(seal['artifacts']): raise ValueError('unsealed mining model')
    return seal


def verify_snapshot(root, *, check_reference=True):
    root = Path(root).resolve()
    _verify_seal(root, 'audit_checksums.json')
    protocol = json.loads((root/'protocol.json').read_text())
    if protocol['code_sha256'] != code_hashes():
        raise ValueError('mining code changed; create a new output snapshot')
    for source in protocol['inputs'].values():
        if _sha256(Path(source['path'])) != source['sha256']:
            raise ValueError(f'mining input changed: {source["path"]}')
    if check_reference:
        _reference_protocol(Path(protocol['reference_root']))
    if (root/'preflight_checksums.json').exists():
        _verify_seal(root, 'preflight_checksums.json')
    return protocol


def _report_quality(audit, counts):
    lines = ['# 候选池质量报告', '',
        '本报告审计生成候选的可用性与分组安全性，不将生成标签视为独立真实错误，也不报告 FNR 改善。', '',
        f'- 生成清单候选：{audit["n_generated_candidates"]}；提取到特征：{audit["n_extracted_candidates"]}。',
        f'- 父观测：{audit["n_extracted_parent_observations"]}；与冻结正确鉴定严格对齐：{audit["n_matched_frozen_parent_observations"]}。',
        f'- 生成方法版本及提取数：`{json.dumps(audit["by_generator_variant"], ensure_ascii=False, sort_keys=True)}`。',
        '- 完整关系图先于筛选构建，包含未提取候选和声明父序列；连接多个冻结组的组件排除。',
        f'- 核验 precursor 质量、理论碎片变化、父观测坐标；父特征一致性核验范围：`{audit["parent_feature_parity"]}`。',
        '- 人源/污染库排除范围读取原生成清单；本步骤没有重新搜索 FASTA，亦未证明候选不在实际样本中。', '',
        '| 来源 | 提取数 | 元数据合格 | QDS 合格 | 元数据合格父观测 | 其中至少两个候选 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in counts.itertuples():
        lines.append(f'| {r.negative_source} | {r.n_extracted} | {r.n_metadata_eligible} | {r.n_eligible} | {r.n_metadata_parent_observations} | {r.n_metadata_parent_observations_ge2} |')
    lines += ['', f'元数据与分组审计通过：{audit["n_metadata_eligible"]}。QDS 尚未提取：{audit["structure_features_missing"]}。',
        '若缺少 QDS，本报告仅为预审；上表合格数为 0 表示尚不能进入正式挖掘，不表示候选全部无效。',
        '', '排除/保留原因：', '', *[f'- `{k}`：{v}' for k, v in audit['eligibility_reasons'].items()], '',
        '详细分布见 `quality_distributions.csv`；逐候选原因及原始特征见 `candidate_pool.csv`。',
        f'本快照挖掘来源为 `{audit["source_selected_for_mining"]}`，模型使用 B+QDS；高信号阈值仅从每个成员拟合集的正确鉴定估计。',
        '随机与困难选择共享父观测、候选资格和数量；可选中同一候选，重合率必须报告。', '']
    return '\n'.join(lines)


def audit_pool(reference_root, features, manifest, config, output_root, *, preflight=False):
    reject_partial_extraction(features)
    root, source = Path(output_root).resolve(), Path(reference_root).resolve()
    if root.exists():
        raise FileExistsError(f'audit output exists: {root}')
    if root.is_relative_to(source):
        raise ValueError('mining output must be separate from frozen reference')
    _, ref = _reference_protocol(source)
    cfg = read_config(config)
    inputs = {name: _provenance(path) for name, path in {
        'features': features, 'manifest': manifest, 'config': config,
        'reference_checksums': source/'artifact_checksums.json'}.items()}
    columns = ref['feature_columns']['b_qds_neg20']
    pool, audit = pool_tools.prepare_pool(pd.read_csv(features), pd.read_csv(manifest, sep='\t'),
        pd.read_csv(source/'cohort.csv'), pd.read_csv(source/'neg20_pool.csv'),
        pd.read_csv(source/'source_outer_fold_manifest.csv'), columns, allow_missing_structure=preflight)
    audit['source_selected_for_mining'] = cfg['candidate_source']
    counts, distributions = pool_tools.quality_tables(pool)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{root.name}.audit.', dir=root.parent))
    try:
        _atomic_csv(stage/'candidate_pool.csv', pool)
        _atomic_csv(stage/'quality_counts.csv', counts)
        _atomic_csv(stage/'quality_distributions.csv', distributions)
        _atomic_json(stage/'quality_audit.json', audit)
        (stage/'quality_report.md').write_text(_report_quality(audit, counts))
        _atomic_json(stage/'protocol.json', {'schema': SCHEMA, **SEMANTICS,
            'reference_root': str(source), 'feature_columns': columns, 'inputs': inputs,
            'settings': cfg, 'code_sha256': code_hashes(),
            'runtime_versions': runtime_versions(),
            'candidate_source': cfg['candidate_source'],
            'scope': 'preflight_only' if preflight else 'manifests_only_no_formal_augmented_training',
            'gate_scope': 'member_fit_correct_group_median_quantiles',
            'ranking_scope': 'within_parent_observation_same_crossfit_miner'})
        _seal(stage, 'audit_checksums.json')
        verify_snapshot(stage)
        os.rename(stage, root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root


def preflight_members(root):
    """Legal candidate inventory only; deliberately contains no hardness scores."""
    root = Path(root).resolve()
    protocol = verify_snapshot(root)
    _fold_data.cache_clear()
    pool = pd.read_csv(root/'candidate_pool.csv')
    records = []
    for fold in range(5):
        for member in range(5):
            real, fit, _, _, _ = member_data(Path(protocol['reference_root']), fold, member, protocol['feature_columns'])
            candidates = pool[IDENTITY_COLUMNS].copy()
            candidates['metadata_eligible'] = pool.metadata_eligible
            candidates['member_fit_eligible'] = (pool.metadata_eligible
                & pool.parent_real_sample_id.isin(fit[SAMPLE]) & pool[GROUP].isin(real[GROUP])
                & pool.negative_source.eq(protocol['settings']['candidate_source']))
            candidates['mining_status'] = 'pending_qds_gate_and_crossfit_score'
            legal = candidates.loc[candidates.member_fit_eligible]
            sizes = legal.groupby(OBSERVATION).size()
            _atomic_csv(root/'preflight_members'/f'fold_{fold}_member_{member}.csv', candidates)
            records.append({**SEMANTICS, 'outer_fold': fold, 'member': member,
                'candidate_source': protocol['settings']['candidate_source'],
                'n_legal_candidates_before_signal_gate': len(legal),
                'n_parent_observations_ge2_before_signal_gate': int(sizes.ge(2).sum()),
                'n_groups_before_signal_gate': int(legal[GROUP].nunique()),
                'status': 'pending_qds_gate_and_crossfit_score'})
    _atomic_csv(root/'preflight_member_summary.csv', pd.DataFrame(records))
    _atomic_json(root/'preflight_status.json', {'schema': SCHEMA, **SEMANTICS,
        'status': 'preflight_only_not_mined', 'n_members': len(records), 'members': records})
    _seal(root, 'preflight_checksums.json')
    return records


@lru_cache(maxsize=1)
def _fold_data(source, fold):
    train = pd.read_csv(source/f'folds/fold_{fold}/train_real_q01.csv')
    test = pd.read_csv(source/f'folds/fold_{fold}/test_real_q01.csv')
    extra = pd.read_csv(source/f'folds/fold_{fold}/fit_neg20.csv')
    template = yaml.safe_load((source/f'configs/fold_{fold}/b_qds_neg20.yaml').read_text())
    reference._validate_inner(train, template)
    return train, test, extra, template


def member_data(source, fold, member, columns):
    # Frozen source is checksum-verified before/after a run. Reuse immutable
    # fold frames across its five members instead of parsing them five times.
    train, test, extra, template = _fold_data(source, fold)
    folds, masks, _ = _configured_predefined_protocol(train, template['data'], 5)
    fit_valid, calibration = _predefined_cv_splits(folds, len(train), 5, train[GROUP])[member]
    fit, valid = _predefined_inner_split(fit_valid, calibration, masks[member], len(train), train[GROUP])
    roles = {'formal_fit': train.iloc[fit], 'formal_valid': train.iloc[valid],
             'formal_calibration': train.iloc[calibration], 'formal_test': test}
    for name, data in roles.items():
        for other, other_data in roles.items():
            if name != other and set(data[GROUP]) & set(other_data[GROUP]):
                raise ValueError('formal reference roles overlap by group')
    blocked = set(pd.concat([roles[k][GROUP] for k in roles if k != 'formal_fit']))
    selected_extra, audit = select_fit_augmentation(extra, blocked)
    legal = pd.concat([roles['formal_fit'], selected_extra], ignore_index=True)
    if legal[SAMPLE].duplicated().any() or legal[GROUP].isna().any():
        raise ValueError('duplicate real fitting IDs or missing group')
    if not np.isfinite(legal[columns].to_numpy(dtype=float)[~legal[columns].isna().to_numpy()]).all():
        raise ValueError('non-finite real fitting features')
    membership = pd.concat([data[[SAMPLE, GROUP, 'label', 'negative_source']].assign(formal_role=name)
                           for name, data in {**roles, 'legal_neg20_fit': selected_extra}.items()],
                          ignore_index=True)
    return legal, roles['formal_fit'], membership, template, audit


def candidate_scope(pool, correct_fit, real_fit, cfg, fold, member):
    correct = correct_fit.loc[correct_fit.label.eq(1)].copy()
    correct['precursor_weak_max_int'] = np.minimum(correct.precursor_light_max_int, correct.precursor_heavy_max_int)
    available = correct.loc[correct.fragment_structure_valid.eq(1)]
    per_group = available.groupby(GROUP)[GATE_COLUMNS].median()
    thresholds = {col: float(per_group[col].quantile(cfg['high_signal_quantile'])) for col in GATE_COLUMNS}
    if not all(np.isfinite(list(thresholds.values()))):
        raise ValueError('no correct fitting evidence to set high-signal gates')
    candidates = pool.copy()
    candidates['member_reason'] = candidates.eligibility_reason
    source = cfg.get('candidate_source', pool_tools.SOURCE_LOCAL)
    good = candidates.pool_eligible & candidates.negative_source.eq(source)
    candidates.loc[candidates.pool_eligible & ~good, 'member_reason'] = 'other_generator'
    allowed = candidates.parent_real_sample_id.isin(correct_fit[SAMPLE]) & candidates[GROUP].isin(real_fit[GROUP])
    candidates.loc[good & ~allowed, 'member_reason'] = 'outside_member_fit'
    good &= allowed
    high_signal = pd.Series(True, index=candidates.index)
    for col, threshold in thresholds.items(): high_signal &= candidates[col].ge(threshold)
    candidates.loc[good & ~high_signal, 'member_reason'] = 'below_high_signal_gate'
    good &= high_signal
    sizes = candidates.loc[good].groupby(OBSERVATION).query_id.nunique()
    pairs = candidates[OBSERVATION].isin(sizes[sizes.ge(2)].index)
    candidates.loc[good & ~pairs, 'member_reason'] = 'fewer_than_two_candidates'
    good &= pairs
    observations = candidates.loc[good, [GROUP, OBSERVATION]].drop_duplicates().copy()
    observations['_hash'] = observations[OBSERVATION].map(lambda x: _digest(cfg['seed'], fold, member, 'parent', x))
    selected = observations.sort_values(['_hash', OBSERVATION]).drop_duplicates(GROUP)
    if cfg['max_parent_groups']: selected = selected.head(cfg['max_parent_groups'])
    capped = candidates[OBSERVATION].isin(selected[OBSERVATION])
    candidates.loc[good & ~capped, 'member_reason'] = 'deterministic_parent_group_cap'
    candidates.loc[good & capped, 'member_reason'] = 'selected_for_scoring'
    candidates['selected_for_scoring'] = good & capped
    return candidates, {'candidate_source': source, 'thresholds': thresholds, 'n_correct_gate_rows': len(available),
        'n_correct_gate_groups': len(per_group), 'n_parent_observations_with_ge2': int(sizes.ge(2).sum()),
        'n_selected_groups': len(selected), 'attrition': candidates.member_reason.value_counts().to_dict()}


def crossfit_score(real, candidates, columns, template, cfg, folder, seed):
    from tools.spec_trainer.src.models.model_manager import ModelManager
    x, y, groups = real[columns], real.label, real[GROUP]
    membership = real[[SAMPLE, GROUP, 'label', 'negative_source']].copy()
    membership['mining_fold'] = -1
    predictions = candidates[IDENTITY_COLUMNS].copy()
    for name, value in SEMANTICS.items(): predictions[name] = value
    predictions['mining_fold'] = -1
    predictions['trust_score'] = np.nan
    audits = []
    for fold, (training, heldout) in enumerate(make_cv_splits(y, groups, cfg['mining_folds'], seed)):
        fit, valid = _inner_split(x, y, groups, training, cfg['valid_size'], seed+fold+1)
        parts = [set(groups.iloc[i]) for i in (fit, valid, heldout)]
        if any(parts[i] & parts[j] for i in range(3) for j in range(i)):
            raise ValueError('miner leaks a held-out parent group')
        if any(y.iloc[i].nunique() != 2 for i in (fit, valid, heldout)):
            raise ValueError('insufficient class groups for mining; do not relax frozen splits')
        membership.loc[heldout, 'mining_fold'] = fold
        membership[f'miner_{fold}_role'] = 'heldout'
        membership.loc[fit, f'miner_{fold}_role'] = 'fit'
        membership.loc[valid, f'miner_{fold}_role'] = 'early_stop'
        score_rows = predictions[GROUP].isin(parts[2])
        model_cfg = copy.deepcopy(template)
        model_cfg['training'].update(num_boost_round=cfg['num_boost_round'],
            early_stopping_rounds=cfg['early_stopping_rounds'])
        if model_cfg['model']['type'] != 'lightgbm': raise ValueError('first mining pilot requires LightGBM')
        model_cfg['model']['params'].update(num_threads=cfg['num_threads'], seed=seed+fold,
                                           deterministic=True, force_col_wise=True)
        model = ModelManager.create(model_cfg, feature_names=columns)
        model.fit(x.iloc[fit], y.iloc[fit], x.iloc[valid], y.iloc[valid])
        if score_rows.any():
            predictions.loc[score_rows, 'trust_score'] = model.predict_proba(candidates.loc[score_rows, columns])
            predictions.loc[score_rows, 'mining_fold'] = fold
        model.save(str(folder/f'miner_{fold}.txt'))
        audits.append({'mining_fold': fold, 'n_fit': len(fit), 'n_early_stop': len(valid),
            'n_heldout_real': len(heldout), 'n_scored_candidates': int(score_rows.sum()),
            'fit_group_digest': _digest(*sorted(parts[0])),
            'early_stop_group_digest': _digest(*sorted(parts[1])),
            'heldout_group_digest': _digest(*sorted(parts[2])),
            'model_config': model_cfg['model'], 'training_config': model_cfg['training']})
    if predictions.trust_score.isna().any() or predictions.mining_fold.lt(0).any():
        raise ValueError('candidate parent missing from crossfit holdout')
    _, errors = as_error_detection(predictions.label.to_numpy(), predictions.trust_score.to_numpy())
    predictions['error_score'] = errors
    return predictions, membership, audits


def paired_selection(predictions, seed, fold, member):
    ranked = predictions.copy()
    ranked['_random_order'] = ranked.query_id.map(lambda q: _digest(seed, fold, member, 'random', q))
    random = ranked.sort_values(['_random_order', 'query_id']).drop_duplicates(OBSERVATION).assign(arm='random')
    hard = ranked.sort_values(['trust_score', 'query_id'], ascending=[False, True]).drop_duplicates(OBSERVATION).assign(arm='hard')
    selections = pd.concat([random, hard], ignore_index=True).drop(columns='_random_order')
    if not random[OBSERVATION].sort_values().reset_index(drop=True).equals(hard[OBSERVATION].sort_values().reset_index(drop=True)):
        raise ValueError('random and hard parent budgets differ')
    return selections.sort_values(['arm', OBSERVATION]).reset_index(drop=True)


def mine_member(root, protocol, pool, fold, member):
    target = root/'members'/f'fold_{fold}_member_{member}'
    if target.exists():
        _verify_seal(target, 'complete.json')
        previous = json.loads((target/'audit.json').read_text())
        if previous['snapshot_sha256'] != _sha256(root/'audit_checksums.json'):
            raise ValueError('member belongs to a different audit snapshot')
        return previous
    real, fit, formal_membership, template, extra_audit = member_data(
        Path(protocol['reference_root']), fold, member, protocol['feature_columns'])
    cfg = protocol['settings']
    scope, gate = candidate_scope(pool, fit, real, cfg, fold, member)
    candidates = scope.loc[scope.selected_for_scoring].reset_index(drop=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.', dir=target.parent))
    try:
        _atomic_csv(stage/'formal_membership.csv', formal_membership)
        _atomic_csv(stage/'candidate_membership.csv', scope[[*IDENTITY_COLUMNS, *pool_tools.QUALITY_COLUMNS,
            'pool_eligible', 'member_reason', 'selected_for_scoring']])
        if len(candidates):
            predictions, membership, miners = crossfit_score(real, candidates, protocol['feature_columns'],
                template, cfg, stage, cfg['seed']+100*fold+10*member)
        else:
            predictions = candidates[IDENTITY_COLUMNS].assign(mining_fold=pd.Series(dtype=int),
                trust_score=pd.Series(dtype=float), error_score=pd.Series(dtype=float))
            for name, value in SEMANTICS.items(): predictions[name] = value
            membership = real[[SAMPLE, GROUP, 'label', 'negative_source']].assign(mining_fold=-1)
            miners = []
        selected = paired_selection(predictions, cfg['seed'], fold, member)
        overlap = len(set(selected.loc[selected.arm.eq('random'), 'query_id']) &
                      set(selected.loc[selected.arm.eq('hard'), 'query_id']))
        n = int(selected.arm.eq('hard').sum())
        _atomic_csv(stage/'mining_membership.csv', membership)
        _atomic_csv(stage/'mining_predictions.csv', predictions)
        _atomic_csv(stage/'selected_candidates.csv', selected)
        audit = {'schema': SCHEMA, **SEMANTICS, 'outer_fold': fold, 'member': member,
            'status': 'complete' if n else 'no_eligible_pairs', 'n_pairs': n,
            'n_scored_candidates': len(predictions), 'n_same_candidate': overlap,
            'same_candidate_fraction': overlap/n if n else None,
            'n_actual_correct_fit': int(real.label.eq(1).sum()),
            'n_actual_error_fit': int(real.label.eq(0).sum()),
            'gate': gate, 'neg20': extra_audit, 'miners': miners,
            'runtime_versions': runtime_versions(),
            'snapshot_sha256': _sha256(root/'audit_checksums.json')}
        _atomic_json(stage/'audit.json', audit)
        _seal(stage, 'complete.json')
        os.rename(stage, target)
        return audit
    finally:
        if stage.exists(): shutil.rmtree(stage)


def summarize(root, protocol):
    rows = []
    for path in sorted((root/'members').glob('fold_*_member_*')):
        _verify_seal(path, 'complete.json')
        audit = json.loads((path/'audit.json').read_text())
        if audit['snapshot_sha256'] != _sha256(root/'audit_checksums.json'):
            raise ValueError('member belongs to a different audit snapshot')
        rows.append({k: audit[k] for k in ('outer_fold', 'member', 'status', 'n_pairs',
            'n_scored_candidates', 'n_same_candidate', 'same_candidate_fraction',
            'n_actual_correct_fit', 'n_actual_error_fit')})
    table = pd.DataFrame(rows)
    _atomic_csv(root/'member_summary.csv', table)
    lines = ['# 按成员挖掘报告', '', f'已完成 {len(rows)}/25 个成员。每个成员为 {protocol["settings"]["mining_folds"]} 折内部挖掘。', '',
        '挖掘器仅使用成员 F + 合法 neg20，自己的早停集也从内部训练组拆出。父组在评分模型的训练/早停中均排除。',
        '正式 V/C/T 不参与高信号阈值估计、挖掘器拟合或候选排序；未训练最终扩增模型。', '',
        '| outer | member | 配对父观测 | 评分候选 | 两臂相同候选 |', '|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["outer_fold"]} | {row["member"]} | {row["n_pairs"]} | {row["n_scored_candidates"]} | {row["n_same_candidate"]} |')
    lines += ['', '各成员 `selected_candidates.csv` 是 random/hard 配对清单；`mining_membership.csv` 记录每个挖掘器的拟合/早停/留出归属。',
        '这些名单不证明错误鉴定检出率改善；下一阶段仍须使用同一冻结测试集做等数量训练对照。', '']
    (root/'mining_report.md').write_text('\n'.join(lines))
    _atomic_json(root/'mining_summary.json', {'schema': SCHEMA, **SEMANTICS,
        'n_completed_members': len(rows), 'complete': len(rows) == 25, 'members': rows,
        'settings': protocol['settings'], 'snapshot_sha256': _sha256(root/'audit_checksums.json')})
    return table


def mine(root, outer_fold=None, member=None):
    root = Path(root).resolve()
    with (root/'.mining.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = verify_snapshot(root)
        _fold_data.cache_clear()
        if protocol['runtime_versions'] != runtime_versions():
            raise ValueError('mining dependency versions changed; create a new snapshot')
        if protocol['scope'] == 'preflight_only':
            raise ValueError('preflight snapshots cannot be mined; extract QDS then create a full audit')
        pool = pd.read_csv(root/'candidate_pool.csv')
        for fold in range(5) if outer_fold is None else [outer_fold]:
            for part in range(5) if member is None else [member]:
                print(f'Mining outer {fold} / member {part}', flush=True)
                mine_member(root, protocol, pool, fold, part)
                summarize(root, protocol)
        verify_snapshot(root)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check-reference', 'preflight', 'audit', 'mine', 'run', 'verify'])
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--outer-fold', type=int, choices=range(5))
    parser.add_argument('--member', type=int, choices=range(5))
    args = parser.parse_args(argv)
    if args.command == 'check-reference':
        if args.reference_root is None: parser.error('--reference-root required')
        _reference_protocol(args.reference_root.resolve())
        return
    if args.output_root is None: parser.error('--output-root required')
    if args.command in ('preflight', 'audit', 'run'):
        if any(getattr(args, key) is None for key in ('reference_root', 'features', 'manifest', 'config')):
            parser.error('audit/run requires --reference-root --features --manifest --config')
        if args.command == 'run' and args.output_root.exists():
            protocol = verify_snapshot(args.output_root)
            for key in ('features', 'manifest', 'config'):
                if _provenance(getattr(args, key)) != protocol['inputs'][key]:
                    raise ValueError(f'resume {key} differs from audit snapshot')
            if str(args.reference_root.resolve()) != protocol['reference_root']:
                raise ValueError('resume reference differs from audit snapshot')
        else:
            audit_pool(args.reference_root, args.features, args.manifest, args.config, args.output_root,
                       preflight=args.command == 'preflight')
        if args.command == 'preflight': preflight_members(args.output_root)
    if args.command in ('run', 'mine'): mine(args.output_root, args.outer_fold, args.member)
    if args.command == 'verify':
        protocol = verify_snapshot(args.output_root)
        if protocol['scope'] != 'preflight_only': summarize(args.output_root, protocol)


if __name__ == '__main__':
    main()
