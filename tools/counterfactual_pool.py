"""Audit generated hypotheses against a frozen real-data relationship graph.

No score or test label chooses a candidate here. All generation rows, including
unextracted/orphan/unavailable rows, participate in graph attachment first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spectrum.psm_identity import li_normalize_sequence, peptide_group_id
from tools.counterfactual_effectiveness import _digest, _prepare_counterfactual
from tools.counterfactual_group_holdout import SOURCE_POSITIVE, SOURCE_LOCAL, SYNTHETIC_SOURCES
from tools.counterfactual_negatives import (
    LOCAL_PROPOSAL_SCHEMA, LOCAL_RANKED_SCHEMA, _heavy_fragment_relationship,
    _fragment_relationship, _precursor_mz, _ppm_error,
)
from spectrum.labeling import HeavyType
from tools.fragment_structure_validation import GROUP, SAMPLE, SEMANTICS
from tools.spec_trainer.src.cohort import COHORT_DEFINITIONS
from tools.spec_trainer.src.sample_groups import assign_leakage_groups
from workflows.fragment_structure import FEATURE_NAMES, VERSION

OBSERVATION = 'parent_observation_id'
GRAPH_COLUMNS = ['sequence', 'query_id', 'parent_id', 'group_id',
                 'candidate_family_id', 'peptide_group_id', 'pair_id', GROUP]
QUALITY_COLUMNS = ['precursor_weak_max_int', 'ms2_charge_paired_ion_count',
    'ms2_structure_main_trace_count', 'ms2_structure_main_cut_fraction',
    'ms2_structure_main_longest_gap_fraction', 'y_count']
MANIFEST_COLUMNS = ['query_id', 'parent_id', 'sequence', 'parent_sequence',
    'charge', 'raw_title', 'rt', 'precursor_mz', 'negative_source',
    'peptide_group_id', 'group_id', 'candidate_family_id',
    'negative_confidence', 'target_exclusion_scope',
    'n_changed_fragment_positions', 'candidate_observed_mass_error_ppm']


def text_column(frame, name):
    return frame[name].astype('string').str.strip().fillna('')


def cohort_mask(frame):
    result = pd.Series(True, index=frame.index)
    for column, expected in COHORT_DEFINITIONS['evidence_observed']:
        if column not in frame:
            raise ValueError(f'candidate extraction missing cohort column: {column}')
        result &= pd.to_numeric(frame[column], errors='coerce').eq(expected)
    return result


def validate_features(frame, columns):
    required = {*columns, 'fragment_structure_valid', 'fragment_structure_version',
                'fragment_structure_status'}
    if required-set(frame):
        raise ValueError(f'full B+QDS extraction required; missing {sorted(required-set(frame))}')
    numeric = frame[columns].apply(pd.to_numeric, errors='raise')
    valid = pd.to_numeric(frame.fragment_structure_valid, errors='raise')
    if (not valid.isin([0, 1]).all()
            or not frame.fragment_structure_version.eq(VERSION).all()
            or not frame.fragment_structure_status.eq('ok').equals(valid.eq(1))
            or text_column(frame, 'fragment_structure_status').eq('').any()
            or np.isinf(numeric.to_numpy()).any()
            or numeric.loc[valid.eq(0), list(FEATURE_NAMES)].notna().any().any()):
        raise ValueError('invalid B+QDS values, version or availability')
    frame.loc[:, columns] = numeric
    frame['precursor_weak_max_int'] = np.minimum(
        frame.precursor_light_max_int, frame.precursor_heavy_max_int)


def coordinates_equal(actual, expected):
    """Permit serialization rounding only, never the extraction mass tolerance."""
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    tolerance = np.maximum(np.abs(np.spacing(b.astype('f4'))).astype(float)*2, 1e-9)
    return np.isfinite(a) & np.isfinite(b) & (np.abs(a-b) <= tolerance)


def _parent_key(row):
    return (str(row.parent_id), str(row.raw_title1), int(row.charge))


def _attach_groups(generated, manifest, frozen, neg20, graph):
    # The original graph contains non-model bridges; neg20 includes new groups
    # absent from that original graph. Neither may be silently merged.
    anchors = pd.concat([x.reindex(columns=GRAPH_COLUMNS) for x in (graph, frozen, neg20)],
                        ignore_index=True)
    anchors['_anchor_group'] = anchors[GROUP]
    if anchors[GROUP].isna().any():
        raise ValueError('reference graph has missing frozen groups')
    anchors['_base'] = anchors[GROUP]
    check = anchors.copy()
    assign_leakage_groups(check, '_base')
    if check.groupby(GROUP)._anchor_group.nunique().gt(1).any():
        raise ValueError('reference graph already splits connected groups')
    # Include manifest rows lost during extraction/postfiltering and their
    # declared parents. They are graph bridges, never invented feature rows.
    declarations = manifest.reindex(columns=GRAPH_COLUMNS).copy()
    parents = declarations.drop(columns='query_id').copy()
    parents['sequence'] = manifest.parent_sequence
    parents = parents.drop_duplicates()
    new = pd.concat([generated.reindex(columns=GRAPH_COLUMNS), declarations, parents],
                    ignore_index=True).drop(columns=GROUP)
    new['_base'] = new.peptide_group_id
    joined = pd.concat([anchors, new], ignore_index=True, sort=False)
    assign_leakage_groups(joined, '_base')
    old = joined.iloc[:len(anchors)]
    counts = old.groupby(GROUP)._anchor_group.nunique()
    bridges = set(counts[counts.gt(1)].index)
    mapping = old.groupby(GROUP)._anchor_group.first()
    component = joined.iloc[len(anchors):len(anchors)+len(generated)][GROUP].reset_index(drop=True)
    return component.map(mapping), component.isin(bridges)


def prepare_pool(features, manifest, frozen, neg20, graph, columns, *, allow_missing_structure=False):
    """Return every extracted candidate with explicit eligibility and provenance."""
    generated, original_audit = _prepare_counterfactual(features.reset_index(drop=True))
    required = set(MANIFEST_COLUMNS)-set(manifest)
    if required:
        raise ValueError(f'generation manifest missing {sorted(required)}')
    manifest = manifest.copy().reset_index(drop=True)
    for name in ['query_id', 'parent_id', 'group_id', 'candidate_family_id',
                 'peptide_group_id', 'sequence', 'parent_sequence', 'negative_source', 'raw_title']:
        manifest[name] = text_column(manifest, name)
        if manifest[name].eq('').any():
            raise ValueError(f'generation manifest has empty {name}')
    if manifest.query_id.duplicated().any():
        raise ValueError('generation manifest has duplicate query IDs')
    if not manifest.negative_source.isin(SYNTHETIC_SOURCES).all():
        raise ValueError('unknown manifest negative source')
    local = manifest.negative_source.eq(SOURCE_LOCAL)
    variants = (manifest['local_proposal_schema'].astype('string').fillna('unspecified')
                if 'local_proposal_schema' in manifest else pd.Series('unspecified', index=manifest.index))
    local_variants = set(variants.loc[local])
    if local_variants - {'unspecified', LOCAL_PROPOSAL_SCHEMA, LOCAL_RANKED_SCHEMA}:
        raise ValueError('unknown local generator variant')
    if len(local_variants) > 1:
        raise ValueError('mixed local generator variants require separate snapshots')
    manifest = manifest.copy()
    manifest['generator_variant'] = manifest.negative_source.where(~local, variants)
    if LOCAL_RANKED_SCHEMA in local_variants:
        required_ranked = {'labeling', 'label_shift_delta', 'n_changed_heavy_fragment_positions',
                          'n_shared_heavy_theoretical_fragments', 'shared_heavy_theoretical_fragment_fraction',
                          'local_selection_score', 'local_selection_rank', 'local_valid_pool_size', 'local_proposal_attempts',
                          'local_start', 'local_end', 'local_original', 'local_replacement',
                          'local_min_shared_fragment_fraction', 'local_fragment_mass_tolerance_da'}
        if required_ranked - set(manifest):
            raise ValueError('ranked local generator metadata is incomplete')
        if not text_column(manifest.loc[local], 'labeling').eq('silac').all():
            raise ValueError('ranked local generator audit supports SILAC only')
    if (not manifest.sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all()
            or not manifest.parent_sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all()
            or not manifest.group_id.equals(manifest.parent_id)
            or not manifest.candidate_family_id.equals(manifest.parent_id)):
        raise ValueError('invalid manifest sequences or family relationships')
    for name in ('charge', 'rt', 'precursor_mz'):
        manifest[name] = pd.to_numeric(manifest[name], errors='raise')
        if not np.isfinite(manifest[name]).all() or manifest[name].le(0).any():
            raise ValueError(f'invalid manifest {name}')
    if not manifest.charge.eq(np.floor(manifest.charge)).all():
        raise ValueError('invalid manifest charge')
    if (not manifest.negative_confidence.eq('silver').all()
            or not manifest.target_exclusion_scope.eq('exact_or_li_substring_v1').all()
            or not np.array_equal(manifest.peptide_group_id, manifest.parent_sequence.map(peptide_group_id))):
        raise ValueError('invalid generation confidence, exclusion scope or parent peptide group')
    for name in ['parent_id', 'raw_title1', 'sequence', 'peptide_group_id', 'query_id']:
        if name not in generated:
            raise ValueError(f'candidate extraction missing {name}')
        generated[name] = text_column(generated, name)
    if generated[['parent_id', 'raw_title1', 'sequence', 'peptide_group_id']].eq('').any().any():
        raise ValueError('empty generated observation identity')
    charge = pd.to_numeric(generated.charge, errors='raise')
    if not (np.isfinite(charge) & charge.ge(1) & charge.eq(np.floor(charge))).all():
        raise ValueError('invalid precursor charge')
    missing_structure = bool(set(FEATURE_NAMES)-set(generated))
    if missing_structure and allow_missing_structure:
        present = [name for name in columns if name not in FEATURE_NAMES]
        if set(present)-set(generated):
            raise ValueError('preflight still requires complete baseline features')
        generated.loc[:, present] = generated[present].apply(pd.to_numeric, errors='raise')
        generated = generated.drop(columns=list(FEATURE_NAMES), errors='ignore')
        generated = pd.concat([generated, pd.DataFrame(np.nan, index=generated.index,
                                                       columns=FEATURE_NAMES)], axis=1)
        generated['fragment_structure_valid'] = 0
        generated['fragment_structure_version'] = VERSION
        generated['fragment_structure_status'] = 'not_extracted_preflight_only'
    validate_features(generated, columns)
    cohort = cohort_mask(generated)
    is_parent = generated.negative_source.eq(SOURCE_POSITIVE)
    if generated.loc[is_parent, 'query_id'].ne('').any():
        raise ValueError('parent rows cannot carry query IDs')
    queries = generated.loc[~is_parent, 'query_id']
    if queries.eq('').any() or queries.duplicated().any() or set(queries)-set(manifest.query_id):
        raise ValueError('candidate query IDs must be unique and present in generation manifest')
    if generated.loc[~is_parent].duplicated(['parent_id', 'raw_title1', 'charge', 'sequence', 'negative_source']).any():
        raise ValueError('duplicate candidate sequence within parent/source')
    m = manifest.set_index('query_id')
    synthetic = generated.loc[~is_parent].copy()
    declared = m.loc[synthetic.query_id].reset_index(drop=True)
    for name in ['sequence', 'parent_id', 'peptide_group_id', 'group_id',
                 'candidate_family_id', 'negative_source']:
        if not np.array_equal(text_column(synthetic, name), declared[name]):
            raise ValueError(f'candidate disagrees with generation manifest: {name}')
    if not np.array_equal(synthetic.raw_title1, declared.raw_title):
        raise ValueError('candidate raw differs from generation manifest')
    for name in ['charge', 'rt', 'precursor_mz']:
        if not coordinates_equal(synthetic[name], declared[name]).all():
            raise ValueError(f'candidate coordinate drift: {name}')
    # Explicitly audit distinguishability; these are theoretical checks, not
    # proof that the changed ions were observable, or that the child is absent.
    if not np.array_equal(declared.group_id, declared.parent_id) or not np.array_equal(
            declared.candidate_family_id, declared.parent_id):
        raise ValueError('generated family identifiers do not attach to the parent')
    for row in declared.itertuples():
        if li_normalize_sequence(row.sequence) == li_normalize_sequence(row.parent_sequence):
            raise ValueError('candidate is I/L equivalent to parent')
        mz = _precursor_mz(row.sequence, int(row.charge))
        ppm = _ppm_error(row.precursor_mz, mz)
        changed, _, _ = _fragment_relationship(row.parent_sequence, row.sequence, .02)
        if abs(ppm) > 20 or changed < 2 or not np.isfinite(ppm):
            raise ValueError('candidate fails precursor compatibility or distinguishability')
        if not np.isclose(ppm, row.candidate_observed_mass_error_ppm,
                          rtol=1e-7, atol=1e-7) or changed != row.n_changed_fragment_positions:
            raise ValueError('generation validity metadata does not reproduce')
        if row.generator_variant == LOCAL_RANKED_SCHEMA:
            bounds = [row.local_start, row.local_end]
            if (not np.isfinite(bounds).all() or any(v != int(v) for v in bounds)
                    or not 0 <= bounds[0] < bounds[1] < len(row.parent_sequence)
                    or not 1 <= bounds[1]-bounds[0] <= 4):
                raise ValueError('invalid ranked local replacement interval')
            start, end = map(int, bounds)
            if (row.local_original != row.parent_sequence[start:end]
                    or len(row.local_replacement) != end-start
                    or sorted(row.local_original) == sorted(row.local_replacement)
                    or row.parent_sequence[:start]+row.local_replacement+row.parent_sequence[end:] != row.sequence):
                raise ValueError('ranked local replacement does not reproduce candidate')
            minimum = row.local_min_shared_fragment_fraction
            if (not np.isfinite(minimum) or not 0 <= minimum <= 1
                    or not np.isclose(row.local_fragment_mass_tolerance_da, .02, rtol=0, atol=1e-12)):
                raise ValueError('ranked local audit requires finite overlap settings and the formal 0.02 Da tolerance')
            if (any(row.sequence.count(aa) != row.parent_sequence.count(aa) for aa in 'KR')
                    or not np.isclose(row.label_shift_delta, 0, rtol=0, atol=1e-9)):
                raise ValueError('ranked local candidate changed SILAC label shift')
            heavy_changed, heavy_shared, heavy_fraction = _heavy_fragment_relationship(
                row.parent_sequence, row.sequence, .02, HeavyType.SILAC)
            _, _, light_fraction = _fragment_relationship(row.parent_sequence, row.sequence, .02)
            if (min(light_fraction, heavy_fraction) < minimum
                    or heavy_changed < 2 or heavy_changed != row.n_changed_heavy_fragment_positions
                    or heavy_shared != row.n_shared_heavy_theoretical_fragments
                    or not np.isclose(heavy_fraction, row.shared_heavy_theoretical_fragment_fraction, rtol=0, atol=1e-10)
                    or not np.isclose(min(light_fraction, heavy_fraction), row.local_selection_score, rtol=0, atol=1e-10)):
                raise ValueError('ranked local theoretical overlap does not reproduce')
            counts = [row.local_selection_rank, row.local_valid_pool_size, row.local_proposal_attempts]
            if (not np.isfinite(counts).all() or any(v != int(v) for v in counts)
                    or not 1 <= counts[0] <= counts[1] <= counts[2]):
                raise ValueError('invalid ranked local proposal budget/rank')
    mapped, bridges = _attach_groups(generated, manifest, frozen, neg20, graph)
    generated[GROUP] = mapped
    parent_rows = generated.loc[is_parent]
    parents = {}
    for row in parent_rows.itertuples():
        key = _parent_key(row)
        if key in parents:
            raise ValueError('multiple parent observations share parent/raw/charge; ambiguous join')
        parents[key] = row
    real = frozen.loc[frozen.label.eq(1)]
    real_lookup = {k: part for k, part in real.groupby(['sequence', 'raw_title1', 'charge'], sort=False)}
    parent_matches, parent_observations = {}, {}
    for key, parent in parents.items():
        obs = _digest('mining_parent_observation_v1', *key,
                      float(np.float32(parent.rt)), float(np.float32(parent.precursor_mz)))
        parent_observations[key] = obs
        options = real_lookup.get((parent.sequence, parent.raw_title1, parent.charge))
        if options is None:
            continue
        matched = options.loc[coordinates_equal(options.rt, parent.rt)
                              & coordinates_equal(options.precursor_mz, parent.precursor_mz)]
        if len(matched) > 1:
            raise ValueError('parent observation matches multiple frozen correct rows')
        if len(matched) == 1:
            target = matched.iloc[0]
            parity_columns = [name for name in columns if not (missing_structure and name in FEATURE_NAMES)]
            old = target[parity_columns].to_numpy(dtype=float)
            new = np.array([getattr(parent, name) for name in parity_columns], dtype=float)
            if not np.allclose(old, new, rtol=1e-9, atol=1e-9, equal_nan=True):
                drift = np.asarray(parity_columns)[~np.isclose(old, new, rtol=1e-9, atol=1e-9, equal_nan=True)]
                raise ValueError(f'parent features differ from frozen reference: {drift.tolist()}')
            parent_matches[key] = (target[SAMPLE], target[GROUP])
    output = generated.loc[~is_parent].copy()
    output[SAMPLE] = 'candidate:' + output.query_id
    output['cohort_available'] = cohort.loc[output.index]
    output['graph_bridge'] = bridges.loc[output.index]
    output['eligibility_reason'] = 'eligible'
    output[OBSERVATION] = ''
    output['parent_real_sample_id'] = ''
    output['metadata_eligible'] = False
    output['parent_sequence'] = output.query_id.map(m.parent_sequence)
    output['generator_variant'] = output.query_id.map(m.generator_variant)
    for idx, row in output.iterrows():
        key = (row.parent_id, row.raw_title1, int(row.charge))
        parent = parents.get(key)
        reason = 'eligible'
        if parent is None:
            reason = 'missing_extracted_parent'
        else:
            output.at[idx, OBSERVATION] = parent_observations[key]
            if (parent.sequence != row.parent_sequence
                    or not coordinates_equal(row.rt, parent.rt)
                    or not coordinates_equal(row.precursor_mz, parent.precursor_mz)):
                raise ValueError('candidate does not inherit its parent observation')
            if key not in parent_matches:
                reason = 'parent_not_frozen_correct'
            else:
                sample, group = parent_matches[key]
                output.at[idx, 'parent_real_sample_id'] = sample
                if not row.graph_bridge and (pd.isna(row[GROUP]) or row[GROUP] != group):
                    raise ValueError('candidate graph group disagrees with frozen parent')
        if row.graph_bridge:
            reason = 'connects_multiple_frozen_groups'
        elif pd.isna(row[GROUP]):
            reason = 'unanchored_group'
        elif not row.cohort_available:
            reason = 'cohort_unavailable'
        output.at[idx, 'metadata_eligible'] = reason == 'eligible'
        if reason == 'eligible' and row.fragment_structure_valid != 1:
            reason = 'qds_unavailable'
        output.at[idx, 'eligibility_reason'] = reason
    output['pool_eligible'] = output.eligibility_reason.eq('eligible')
    output['label_confidence'] = 'silver_generated_not_independent_truth'
    for name, value in SEMANTICS.items(): output[name] = value
    output = output.sort_values(SAMPLE).reset_index(drop=True)
    audit = {**SEMANTICS, 'n_input_feature_rows': len(features), 'n_generated_candidates': len(manifest),
        'n_extracted_candidates': len(output), 'n_manifest_candidates_without_features': len(manifest)-len(output),
        'n_extracted_parent_observations': len(parents), 'n_matched_frozen_parent_observations': len(parent_matches),
        'by_source': output.groupby('negative_source').size().to_dict(),
        'by_generator_variant': output.groupby('generator_variant').size().to_dict(),
        'eligibility_reasons': output.eligibility_reason.value_counts().to_dict(),
        'original_source_audit': original_audit,
        'full_graph_before_quality_filters': True, 'qds_version': VERSION,
        'target_exclusion_scope': 'generation_manifest_exact_or_li_substring_v1',
        'target_fasta_search_repeated': False, 'distinguishing_fragment_scope': 'theoretical_only',
        'new_truth_confirmation': False,
        'structure_features_missing': missing_structure,
        'parent_feature_parity': 'B_only_QDS_pending' if missing_structure else 'B_plus_QDS',
        'n_metadata_eligible': int(output.metadata_eligible.sum())}
    return output, audit


def quality_tables(pool):
    rows, counts = [], []
    for source, frame in pool.groupby('negative_source', sort=True):
        good = frame.loc[frame.pool_eligible]
        sizes = good.groupby(OBSERVATION).size()
        metadata = frame.loc[frame.metadata_eligible]
        metadata_sizes = metadata.groupby(OBSERVATION).size()
        counts.append({**SEMANTICS, 'negative_source': source, 'n_extracted': len(frame),
            'n_eligible': len(good), 'n_groups': int(good[GROUP].nunique()),
            'n_parent_observations': len(sizes), 'n_parent_observations_ge2': int(sizes.ge(2).sum()),
            'n_metadata_eligible': len(metadata), 'n_metadata_parent_observations': len(metadata_sizes),
            'n_metadata_parent_observations_ge2': int(metadata_sizes.ge(2).sum())})
        for feature in QUALITY_COLUMNS:
            values = metadata[feature].dropna()
            rows.append({**SEMANTICS, 'negative_source': source, 'feature': feature,
                'population': 'metadata_eligible_before_qds_availability_filter',
                'n_available': len(values), **{f'q{q}': float(values.quantile(q/100)) if len(values) else None
                                               for q in (10, 50, 90)}})
    return pd.DataFrame(counts), pd.DataFrame(rows)
