"""Incomplete CSVs must not bypass validation by using standalone build commands."""
import pytest

from tools import counterfactual_mining, fragment_reliability_ablation
from tools import fragment_structure_neg20, fragment_structure_validation
from tools.extraction_integrity import reject_partial_extraction


def test_guard_accepts_unmarked_csv_and_rejects_producer_partial_marker(tmp_path):
    features = tmp_path/'features.csv'
    features.write_text('label\n0\n')
    reject_partial_extraction(features)
    features.with_suffix('.csv.PARTIAL_INCOMPLETE').write_text('worker failed')
    with pytest.raises(ValueError, match='incomplete feature extraction'):
        reject_partial_extraction(features)


@pytest.mark.parametrize('via_symlink', [False, True])
@pytest.mark.parametrize('consumer', ['structure', 'source_structure', 'neg20', 'reliability', 'mining'])
def test_standalone_consumers_refuse_partial_csv_before_freezing_bundle(tmp_path, consumer, via_symlink):
    features = tmp_path/'features.csv'
    features.write_text('label\n0\n')
    features.with_suffix('.csv.PARTIAL_INCOMPLETE').write_text('worker failed')
    if via_symlink:
        alias = tmp_path/'input.csv'
        alias.symlink_to(features)
        features = alias
    output = tmp_path/'output'
    absent = tmp_path/'unused'
    with pytest.raises(ValueError, match='incomplete feature extraction'):
        if consumer == 'structure':
            fragment_structure_validation.build_bundle(features, absent, absent, absent, output)
        elif consumer == 'source_structure':
            fragment_structure_validation.build_bundle(absent, features, absent, absent, output)
        elif consumer == 'neg20':
            fragment_structure_neg20.build_bundle(absent, features, output)
        elif consumer == 'reliability':
            fragment_reliability_ablation.build_bundle(absent, features, output)
        else:
            counterfactual_mining.audit_pool(absent, features, absent, absent, output)
    assert not output.exists()


def test_alias_partial_marker_is_not_lost_when_resolving_feature_path(tmp_path):
    features = tmp_path/'features.csv'
    features.write_text('label\n0\n')
    alias = tmp_path/'input.csv'
    alias.symlink_to(features)
    alias.with_suffix('.csv.PARTIAL_INCOMPLETE').write_text('alias extraction incomplete')
    with pytest.raises(ValueError, match='incomplete feature extraction'):
        reject_partial_extraction(alias)
