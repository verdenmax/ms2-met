"""Validate selected silver hypotheses against one member's real fitting rows."""
import hashlib

import numpy as np
import pandas as pd

if __package__:
    from .sample_groups import prepare_cv_groups
else:
    from sample_groups import prepare_cv_groups

SAMPLE = 'experiment_sample_id'
GROUP = 'leakage_group_id'
SOURCES = {'synthetic_composition_shuffle', 'synthetic_kr_position_shuffle',
           'synthetic_local_mass_gap'}


def validate_member_augmentation(selected, real_fit, blocked, feature_cols):
    required = {SAMPLE, GROUP, 'query_id', 'parent_id', 'parent_real_sample_id',
                'parent_observation_id', 'parent_sequence', 'sequence', 'label',
                'label_confidence', 'negative_source', *feature_cols}
    if required - set(selected):
        raise ValueError(f'member augmentation missing columns: {sorted(required-set(selected))}')
    for column in required - set(feature_cols):
        if selected[column].astype('string').str.strip().fillna('').eq('').any():
            raise ValueError(f'member augmentation contains empty {column}')
    for column in (SAMPLE, 'query_id', 'parent_observation_id'):
        if selected[column].duplicated().any():
            raise ValueError(f'member augmentation contains duplicate {column}')
    if (not selected.label.eq(0).all()
            or not selected.label_confidence.eq('silver_generated_not_independent_truth').all()
            or not selected.negative_source.isin(SOURCES).all()):
        raise ValueError('member augmentation requires silver synthetic stored-label-zero rows')
    if selected.empty:
        return {'n_synthetic_fit': 0, 'n_parent_observations': 0, 'n_groups': 0,
                'sample_ids_sha256': hashlib.sha256(b'').hexdigest(), 'label_confidence': 'silver'}
    parent = real_fit.set_index(SAMPLE)
    if parent.index.duplicated().any() or not selected.parent_real_sample_id.isin(parent.index).all():
        raise ValueError('synthetic parent must belong to this member real fitting set')
    matched = parent.loc[selected.parent_real_sample_id].reset_index(drop=True)
    work = selected.reset_index(drop=True)
    if (not matched.label.eq(1).all() or not matched[GROUP].equals(work[GROUP])
            or not matched.sequence.astype(str).equals(work.parent_sequence.astype(str))):
        raise ValueError('synthetic parent identity/group/label differs from its real fitting parent')
    if set(work[SAMPLE]) & set(pd.concat([real_fit[SAMPLE], blocked[SAMPLE]])):
        raise ValueError('synthetic sample ID collides with a real row')
    if set(work[GROUP]) & set(blocked[GROUP]):
        raise ValueError('synthetic groups overlap validation/calibration/test')
    numeric = work[feature_cols].apply(pd.to_numeric, errors='raise')
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError('synthetic features contain infinity')
    # Catch sequence/family bridges even if a caller forged a plausible group ID.
    combined = pd.concat([real_fit, blocked, work], ignore_index=True, sort=False)
    prepare_cv_groups(combined, GROUP, frozen_group_graph=True)
    return {'n_synthetic_fit': len(work), 'n_parent_observations': int(work.parent_observation_id.nunique()),
            'n_groups': int(work[GROUP].nunique()), 'label_confidence': 'silver',
            'sample_ids_sha256': hashlib.sha256('\n'.join(sorted(work[SAMPLE].astype(str))).encode()).hexdigest()}
