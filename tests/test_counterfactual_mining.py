"""Value-level membership, parent validation and actual crossfit mining checks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from spectrum.psm_identity import peptide_group_id
from tools import counterfactual_mining as mining
from tools import counterfactual_pool as pool
from tools import fragment_structure_validation as reference
from tools import fragment_structure_neg20 as neg20
from tools.counterfactual_negatives import _fragment_relationship, _precursor_mz, _ppm_error
from tests.test_fragment_structure_validation import inputs
from tests.test_fragment_structure_neg20 import extended
from workflows.fragment_structure import FEATURE_NAMES


def fixture(tmp_path):
    paths = inputs(tmp_path)
    # Replace synthetic fixture identifiers with legal amino-acid sequences and
    # regenerate real identities before freezing the experimental reference.
    source = pd.read_csv(paths['source_features'])
    extracted = pd.read_csv(paths['features'])
    seqs = {old: 'M' + ''.join('ACDEFGH'[i//7**j % 7] for j in range(4)) + 'TVR'
            for i, old in enumerate(source.sequence.unique())}
    for frame in (source, extracted):
        frame.sequence = frame.sequence.map(seqs)
        frame.precursor_mz = frame.sequence.map(lambda s: round(_precursor_mz(s, 2), 4))
    graph = pd.read_csv(paths['manifest'])
    identity = reference._real_with_identity(source)
    for col in (reference.SAMPLE, 'sequence', 'peptide_group_id'):
        graph[col] = identity[col]
    graph[reference.GROUP] = graph.peptide_group_id
    for name, frame in [('source_features', source), ('features', extracted), ('manifest', graph)]:
        frame.to_csv(paths[name], index=False)
    first = reference.build_bundle(**paths, output_root=tmp_path/'qds')
    extra_features = tmp_path/'extended.csv'
    extended(extracted).to_csv(extra_features, index=False)
    frozen = neg20.build_bundle(first, extra_features, tmp_path/'neg20')
    correct = pd.read_csv(frozen/'cohort.csv').query('label == 1').iloc[::2]
    rows, declarations = [], []
    rng = np.random.default_rng(70)
    for i, (_, row) in enumerate(correct.iterrows()):
        parent = row.to_dict()
        pid = f'P{i}'
        parent.update(parent_id=pid, query_id='', group_id=pid, candidate_family_id=pid,
                      negative_source=pool.SOURCE_POSITIVE, label_type='positive',
                      peptide_group_id=peptide_group_id(row.sequence))
        rows.append(parent)
        used = set(seqs.values())
        for j in range(2):
            while True:
                child = ''.join(rng.permutation(list(row.sequence[:-1])))+'R'
                if child not in used and _fragment_relationship(row.sequence, child, .02)[0] >= 2:
                    used.add(child)
                    break
            query = f'Q{i}_{j}'
            candidate = {**parent, 'sequence': child, 'query_id': query, 'label': 0,
                         'label_type': 'negative', 'negative_source': pool.SOURCE_LOCAL,
                         'precursor_light_max_int': 10+j, 'precursor_heavy_max_int': 10+j,
                         'ms2_charge_paired_ion_count': 10+j}
            rows.append(candidate)
            declarations.append({**candidate, 'parent_sequence': row.sequence, 'raw_title': row.raw_title1,
                'negative_confidence': 'silver', 'target_exclusion_scope': 'exact_or_li_substring_v1',
                'candidate_observed_mass_error_ppm': _ppm_error(row.precursor_mz, _precursor_mz(child, 2)),
                'n_changed_fragment_positions': _fragment_relationship(row.sequence, child, .02)[0]})
    features, manifest, config = [tmp_path/name for name in ('candidates.csv', 'generation.tsv', 'mining.yaml')]
    pd.DataFrame(rows).to_csv(features, index=False)
    pd.DataFrame(declarations).to_csv(manifest, index=False, sep='\t')
    config.write_text(yaml.safe_dump({'schema': mining.SCHEMA, 'seed': 7, 'mining_folds': 3,
        'max_parent_groups': 5, 'high_signal_quantile': .5, 'valid_size': .25,
        'num_boost_round': 3, 'early_stopping_rounds': 2, 'num_threads': 1}))
    return dict(reference_root=frozen, features=features, manifest=manifest, config=config)


def prepare(args):
    root = args['reference_root']
    return pool.prepare_pool(pd.read_csv(args['features']), pd.read_csv(args['manifest'], sep='\t'),
        pd.read_csv(root/'cohort.csv'), pd.read_csv(root/'neg20_pool.csv'),
        pd.read_csv(root/'source_outer_fold_manifest.csv'),
        json.loads((root/'protocol.json').read_text())['feature_columns']['b_qds_neg20'])


@pytest.mark.parametrize('candidate_source', sorted(pool.SYNTHETIC_SOURCES))
def test_configured_source_matches_audit_protocol_report_and_selection(tmp_path, candidate_source):
    args = fixture(tmp_path)
    features = pd.read_csv(args['features'])
    features.loc[features.label.eq(0), 'negative_source'] = candidate_source
    features.to_csv(args['features'], index=False)
    manifest = pd.read_csv(args['manifest'], sep='\t')
    manifest['negative_source'] = candidate_source
    manifest.to_csv(args['manifest'], sep='\t', index=False)
    cfg = yaml.safe_load(args['config'].read_text())
    cfg['candidate_source'] = candidate_source
    args['config'].write_text(yaml.safe_dump(cfg))

    root = mining.audit_pool(**args, output_root=tmp_path/'audit')
    protocol = mining.verify_snapshot(root)
    audit = json.loads((root/'quality_audit.json').read_text())
    assert protocol['settings']['candidate_source'] == candidate_source
    assert protocol['candidate_source'] == candidate_source
    assert audit['source_selected_for_mining'] == candidate_source
    assert f'本快照挖掘来源为 `{candidate_source}`' in (root/'quality_report.md').read_text()
    candidates = pd.read_csv(root/'candidate_pool.csv')
    real, fit, _, _, _ = mining.member_data(args['reference_root'], 0, 0, protocol['feature_columns'])
    scoped, member_audit = mining.candidate_scope(candidates, fit, real, cfg, 0, 0)
    selected = scoped.loc[scoped.selected_for_scoring]
    assert len(selected) > 0
    assert selected.negative_source.eq(candidate_source).all()
    assert member_audit['candidate_source'] == candidate_source


@pytest.mark.parametrize('problem', ['coordinate', 'parent_drift', 'query', 'il_equivalent', 'missing_qds'])
def test_rejects_invalid_candidates(tmp_path, problem):
    args = fixture(tmp_path)
    features = pd.read_csv(args['features'])
    if problem == 'coordinate': features.loc[1, 'rt'] += 1
    elif problem == 'parent_drift': features.loc[0, 'precursor_light_max_int'] += 1
    elif problem == 'query': features.loc[1, 'query_id'] = 'not_declared'
    elif problem == 'missing_qds': features = features.drop(columns=FEATURE_NAMES[0])
    elif problem == 'il_equivalent':
        features.loc[1, 'sequence'] = features.loc[0, 'sequence']
        manifest = pd.read_csv(args['manifest'], sep='\t')
        manifest.loc[0, 'sequence'] = features.loc[0, 'sequence']
        manifest.to_csv(args['manifest'], sep='\t', index=False)
    features.to_csv(args['features'], index=False)
    with pytest.raises(ValueError): prepare(args)


def test_manifest_only_bridge_excludes_entire_component(tmp_path):
    args = fixture(tmp_path)
    candidates, _ = prepare(args)
    assert candidates.pool_eligible.any()
    manifest = pd.read_csv(args['manifest'], sep='\t')
    hidden = manifest.iloc[[0]].copy()
    hidden['query_id'] = 'unextracted_bridge'
    hidden['sequence'] = manifest.iloc[2].parent_sequence
    pd.concat([manifest, hidden]).to_csv(args['manifest'], sep='\t', index=False)
    candidates, audit = prepare(args)
    touched = candidates.parent_id.isin(manifest.parent_id.iloc[[0, 2]])
    assert candidates.loc[touched, 'graph_bridge'].all()
    assert not candidates.loc[touched, 'pool_eligible'].any()
    assert audit['n_manifest_candidates_without_features'] == 1


def test_real_crossfit_mining_is_parent_heldout_paired_and_resumable(tmp_path):
    pytest.importorskip('lightgbm')
    args = fixture(tmp_path)
    root = mining.audit_pool(**args, output_root=tmp_path/'audit')
    mining.mine(root, 0, 0)
    member = root/'members/fold_0_member_0'
    selected = pd.read_csv(member/'selected_candidates.csv')
    predictions = pd.read_csv(member/'mining_predictions.csv')
    membership = pd.read_csv(member/'mining_membership.csv')
    formal = pd.read_csv(member/'formal_membership.csv')
    assert 0 < len(selected) <= 10
    assert selected.groupby('arm').size().nunique() == 1
    assert selected.groupby(pool.OBSERVATION).arm.nunique().eq(2).all()
    for fold in range(3):
        scored = predictions.loc[predictions.mining_fold.eq(fold)]
        used = membership.loc[membership[f'miner_{fold}_role'].ne('heldout')]
        assert set(scored[mining.GROUP]).isdisjoint(used[mining.GROUP])
    blocked = formal.loc[formal.formal_role.isin(['formal_valid', 'formal_calibration', 'formal_test'])]
    assert set(membership[mining.GROUP]).isdisjoint(blocked[mining.GROUP])
    assert set(selected.parent_real_sample_id) <= set(membership[mining.SAMPLE])
    assert np.allclose(predictions.error_score, 1-predictions.trust_score)
    before = (member/'complete.json').read_bytes()
    mining.mine(root, 0, 0)
    assert before == (member/'complete.json').read_bytes()
    (member/'miner_0.txt').write_text('tampered')
    with pytest.raises(ValueError, match='changed'): mining.mine(root, 0, 0)


def test_high_signal_gate_only_uses_correct_formal_fit_and_empty_scope(tmp_path):
    args = fixture(tmp_path)
    candidates, _ = prepare(args)
    protocol = json.loads((args['reference_root']/'protocol.json').read_text())
    real, fit, formal, _, _ = mining.member_data(args['reference_root'], 0, 0, protocol['feature_columns']['b_qds_neg20'])
    cfg = mining.read_config(args['config'])
    scoped, audit = mining.candidate_scope(candidates, fit, real, cfg, 0, 0)
    allowed = set(formal.loc[formal.formal_role.eq('formal_fit'), mining.SAMPLE])
    assert set(scoped.loc[scoped.selected_for_scoring, 'parent_real_sample_id']) <= allowed
    real.loc[real.label.eq(0), 'precursor_light_max_int'] = 1e12
    _, again = mining.candidate_scope(candidates, fit, real, cfg, 0, 0)
    assert audit == again
    candidates['ms2_charge_paired_ion_count'] = -1
    scoped, _ = mining.candidate_scope(candidates, fit, real, cfg, 0, 0)
    assert not scoped.selected_for_scoring.any()


def test_missing_qds_preflight_is_not_a_completed_mining_result(tmp_path):
    args = fixture(tmp_path)
    d = pd.read_csv(args['features']).drop(columns=list(FEATURE_NAMES))
    d.to_csv(args['features'], index=False)
    root = mining.audit_pool(**args, output_root=tmp_path/'preflight', preflight=True)
    report = mining.preflight_members(root)
    assert len(report) == 25
    audit = json.loads((root/'quality_audit.json').read_text())
    assert audit['structure_features_missing'] and audit['n_metadata_eligible'] > 0
    with pytest.raises(ValueError, match='cannot be mined'): mining.mine(root, 0, 0)
    with args['manifest'].open('a') as f: f.write('\n')
    with pytest.raises(ValueError, match='input changed'): mining.verify_snapshot(root)


def test_empty_candidate_scope_produces_explicit_empty_manifests(tmp_path):
    args = fixture(tmp_path)
    d = pd.read_csv(args['features'])
    d.loc[d.label.eq(0), ['precursor_light_max_int', 'precursor_heavy_max_int']] = 0
    d.to_csv(args['features'], index=False)
    root = mining.audit_pool(**args, output_root=tmp_path/'empty')
    mining.mine(root, 0, 0)
    member = root/'members/fold_0_member_0'
    audit = json.loads((member/'audit.json').read_text())
    assert audit['status'] == 'no_eligible_pairs' and audit['n_pairs'] == 0
    assert not list(member.glob('miner_*.txt'))
    assert pd.read_csv(member/'selected_candidates.csv').empty


def test_pair_selection_ranks_only_within_parent_and_keeps_equal_budgets():
    d = pd.DataFrame({'query_id': ['a1', 'a2', 'b1', 'b2'],
        pool.OBSERVATION: ['a', 'a', 'b', 'b'], 'trust_score': [.1, .2, .9, .8]})
    selected = mining.paired_selection(d, 9, 0, 0)
    assert set(selected.loc[selected.arm.eq('hard'), 'query_id']) == {'a2', 'b1'}
    shuffled = mining.paired_selection(d.sample(frac=1, random_state=19), 9, 0, 0)
    pd.testing.assert_frame_equal(selected, shuffled)
    assert selected.groupby('arm').size().to_dict() == {'hard': 2, 'random': 2}
