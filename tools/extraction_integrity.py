"""Reject explicitly incomplete extraction artifacts at every consumption boundary."""
from pathlib import Path


def reject_partial_extraction(features_path):
    """A CSV can exist after extraction failure; its presence is not completion."""
    features_path = Path(features_path).expanduser()
    # Consumers resolve symlinks when recording provenance. Check both the
    # supplied alias and the actual producer path before accepting either.
    for path in {features_path, features_path.resolve()}:
        marker = path.with_suffix(path.suffix + '.PARTIAL_INCOMPLETE')
        if marker.exists() or marker.is_symlink():
            raise ValueError(f'incomplete feature extraction: {marker}')
