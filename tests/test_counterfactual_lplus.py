"""L+ constrains isotope coordinates; theoretical hardness is not error truth."""
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest

from spectrum.labeling import HeavyType
from spectrum.psm_identity import li_normalize_sequence
from tools import counterfactual_negatives as generation
from tests.test_counterfactual_negatives import _parent, _target, _all_source_config
from tests.test_counterfactual_mining import fixture, prepare


def config(**updates):
    values = dict(composition_shuffle_per_parent=0, kr_position_shuffle_per_parent=0,
                  local_denovo_per_parent=4, local_candidate_pool_size=12,
                  max_attempts_per_source=120, local_strategy='label_preserving_overlap')
    values.update(updates)
    return _all_source_config(**values)


def test_heavy_overlap_tracks_label_positions_even_when_light_masses_overlap():
    # K/Q differ by ~0.036 Da. At this diagnostic tolerance all light ions
    # match, but moving K changes b2 and y2 by its SILAC shift.
    assert generation._fragment_relationship('AQKR', 'AKQR', .04) == (0, 6, 1.0)
    assert generation._heavy_fragment_relationship(
        'AQKR', 'AKQR', .04, HeavyType.SILAC) == (2, 4, 4/6)


def test_lplus_recipes_keep_baseline_budget_and_use_independent_outputs():
    from tools import silac_improvements as pipeline
    root = Path(__file__).resolve().parents[1]
    baseline = generation.load_job(str(root/'config/counterfactual/2da_label_dev_train.negatives.ini'))
    cfg = pipeline.load_config(root/'config/silac_improvements_lplus.yaml')
    enhanced = generation.load_job(str(root/cfg['generation']['negative_config']))
    generation._validate_config(enhanced.build)
    assert replace(enhanced.build, local_strategy='random_mass_gap') == baseline.build
    assert enhanced.max_parents == baseline.max_parents == 5000
    assert cfg['generation']['enabled']
    assert cfg['output_root'] != pipeline.load_config(root/'config/silac_improvements.yaml')['output_root']
    for name in ('output_psms', 'output_manifest', 'output_audit'):
        assert getattr(enhanced, name) != getattr(baseline, name)
    stage = next(s for s in pipeline.stages(cfg) if s['name'] == 'negatives')
    details = pipeline._recipe_details(stage, cfg, {'mining'})
    assert details['local_strategy'] == 'label_preserving_overlap'
    assert details['local_candidate_pool_size'] == 32


def test_lplus_preserves_label_shift_is_distinguishable_and_deterministic():
    parent, cfg = _parent(), config()
    result = generation.build_counterfactual_negatives([parent], _target(parent._sequence), cfg)
    rows = result.manifest
    assert len(rows) == 4
    assert rows.local_proposal_schema.eq(generation.LOCAL_RANKED_SCHEMA).all()
    assert rows.label_shift_delta.eq(0).all()
    assert rows.k_count_delta.eq(0).all() and rows.r_count_delta.eq(0).all()
    assert rows.n_changed_fragment_positions.ge(2).all()
    assert rows.n_changed_heavy_fragment_positions.ge(2).all()
    assert rows.local_selection_rank.tolist() == [1, 2, 3, 4]
    assert rows.local_valid_pool_size.eq(12).all()
    assert rows.local_proposal_attempts.le(cfg.max_attempts_per_source).all()
    assert np.allclose(rows.local_selection_score, np.minimum(
        rows.shared_theoretical_fragment_fraction, rows.shared_heavy_theoretical_fragment_fraction))
    assert rows.local_selection_score.is_monotonic_decreasing
    assert rows.negative_confidence.eq('silver').all()
    assert not rows.local_uses_observed_fragment_anchors.any()
    assert rows.sequence.map(li_normalize_sequence).is_unique
    again = generation.build_counterfactual_negatives([parent], _target(parent._sequence), cfg)
    pd.testing.assert_frame_equal(rows, again.manifest)
    for child in result.psms[1:]:
        assert child._precursor_mz == parent._precursor_mz
        assert child.get_heavy_info(HeavyType.SILAC)[0] == pytest.approx(parent.get_heavy_info(HeavyType.SILAC)[0])


def test_lplus_parallel_matches_serial_and_keeps_ck_candidates_unchanged():
    parents = [_parent(raw=f'raw{i}') for i in range(3)]
    cfg = config(composition_shuffle_per_parent=1, kr_position_shuffle_per_parent=1)
    target = _target(parents[0]._sequence)
    serial = generation.build_counterfactual_negatives(parents, target, cfg)
    parallel = generation.build_counterfactual_negatives(parents, target, cfg, workers=2, worker_chunk_size=1)
    pd.testing.assert_frame_equal(serial.manifest, parallel.manifest)
    assert serial.audit['failures'] == parallel.audit['failures']
    baseline = generation.build_counterfactual_negatives(parents, target, replace(cfg, local_strategy='random_mass_gap'))
    columns = ['query_id', 'sequence', 'raw_title', 'negative_source']
    left = serial.manifest.loc[serial.manifest.negative_source.ne(generation.SOURCE_LOCAL_MASS_GAP), columns]
    right = baseline.manifest.loc[baseline.manifest.negative_source.ne(generation.SOURCE_LOCAL_MASS_GAP), columns]
    pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))


def test_ranked_pool_rejects_target_and_contaminant_before_ranking_and_never_falls_back():
    parent, cfg = _parent(), config(local_candidate_pool_size=3, max_attempts_per_source=100)
    index = generation._build_mass_gap_index(cfg)
    selected, _ = generation._ranked_local_proposals(
        parent, _target(parent._sequence), None, set(), cfg, index, random.Random(4))
    excluded = selected[0][0].sequence
    candidates, failures = generation._ranked_local_proposals(
        parent, _target(parent._sequence), _target(excluded), set(), cfg, index, random.Random(4))
    assert excluded not in {p.sequence for p, _ in candidates}
    assert failures[generation.SOURCE_LOCAL_MASS_GAP+':contaminant_exact_or_li'] >= 1
    # A bounded search with no proposals reports a shortfall; it cannot silently
    # switch back to an easier strategy or accept a forbidden peptide.
    impossible = config(local_min_segment_length=1, local_max_segment_length=1,
                        max_attempts_per_source=4, local_denovo_per_parent=1)
    result = generation._generate_for_parent(
        parent, _target(parent._sequence), None, impossible,
        generation._build_mass_gap_index(impossible))
    assert not result.children
    assert result.failures[generation.SOURCE_LOCAL_MASS_GAP+':shortfall'] == 1


@pytest.mark.parametrize('changes', [
    {'local_strategy': 'unknown'}, {'local_candidate_pool_size': 0},
    {'local_candidate_pool_size': True}, {'local_candidate_pool_size': 2},
    {'local_max_segment_length': 5}, {'precursor_mass_tolerance_ppm': float('nan')},
    {'fragment_mass_tolerance_da': float('inf')},
])
def test_invalid_lplus_settings_fail_before_generation(changes):
    with pytest.raises(ValueError):
        generation._validate_config(config(**changes))


def ranked_fixture(tmp_path):
    args = fixture(tmp_path)
    anchors = pd.read_csv(args['features']).query('label == 1').head(4)
    cfg = config(local_denovo_per_parent=2, local_candidate_pool_size=4)
    index = generation._build_mass_gap_index(cfg)
    target = _target('|'.join(pd.read_csv(args['reference_root']/'cohort.csv').sequence))
    rows, declarations = [], []
    for _, anchor in anchors.iterrows():
        parent = _parent(anchor.sequence, raw=anchor.raw_title1)
        parent._rt, parent._precursor_mz = np.float32(anchor.rt), np.float32(anchor.precursor_mz)
        result = generation._generate_for_parent(parent, target, None, cfg, index)
        if not result.children:
            continue
        pid = result.children[0]._parent_id
        original = {**anchor.to_dict(), 'parent_id': pid, 'group_id': pid, 'candidate_family_id': pid}
        rows.append(original)
        for child in result.children:
            rows.append({**original, 'query_id': child._query_id, 'sequence': child._sequence,
                         'label': 0, 'label_type': 'negative', 'negative_source': generation.SOURCE_LOCAL_MASS_GAP})
        declarations.extend(result.manifest_rows)
    assert declarations, 'fixture must produce real L+ proposals'
    pd.DataFrame(rows).to_csv(args['features'], index=False)
    pd.DataFrame(declarations).to_csv(args['manifest'], index=False, sep='\t')
    return args


def test_pool_preserves_and_rechecks_variant_metadata(tmp_path):
    args = ranked_fixture(tmp_path)
    candidates, audit = prepare(args)
    assert candidates.generator_variant.eq(generation.LOCAL_RANKED_SCHEMA).all()
    assert audit['by_generator_variant'] == {generation.LOCAL_RANKED_SCHEMA: len(candidates)}
    assert candidates.label_confidence.eq('silver_generated_not_independent_truth').all()


@pytest.mark.parametrize('labeling', ['n15', 'c13', None])
def test_pool_cannot_apply_silac_rules_to_other_or_missing_labeling(tmp_path, labeling):
    args = ranked_fixture(tmp_path)
    manifest = pd.read_csv(args['manifest'], sep='\t')
    manifest['labeling'] = labeling
    manifest.to_csv(args['manifest'], index=False, sep='\t')
    with pytest.raises(ValueError, match='SILAC only'):
        prepare(args)


@pytest.mark.parametrize('problem', ['mixed', 'unknown', 'shift', 'overlap', 'rank', 'interval', 'replacement', 'missing'])
def test_pool_rejects_mixed_or_forged_lplus_metadata(tmp_path, problem):
    args = ranked_fixture(tmp_path)
    manifest = pd.read_csv(args['manifest'], sep='\t')
    if problem == 'mixed':
        manifest.loc[0, 'local_proposal_schema'] = generation.LOCAL_PROPOSAL_SCHEMA
    elif problem == 'unknown':
        manifest['local_proposal_schema'] = 'pretend_spectrum_guided'
    elif problem == 'shift':
        manifest.loc[0, 'label_shift_delta'] = 8.014204
    elif problem == 'overlap':
        manifest.loc[0, 'shared_heavy_theoretical_fragment_fraction'] = 99
    elif problem == 'rank':
        manifest.loc[0, 'local_selection_rank'] = 0
    elif problem == 'interval':
        manifest.loc[0, 'local_start'] = -1
    elif problem == 'replacement':
        manifest.loc[0, 'local_replacement'] = 'XX'
    else:
        manifest = manifest.drop(columns='local_selection_score')
    manifest.to_csv(args['manifest'], index=False, sep='\t')
    with pytest.raises(ValueError):
        prepare(args)
