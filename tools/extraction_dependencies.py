"""Active extraction inputs shared by preflight and immutable run checks."""
from __future__ import annotations

import configparser
import hashlib
from pathlib import Path

from spectrum.labeling import HeavyType, parse_heavy_type
from spectrum.psm_dataset_manifest import manifest_path
from workflows.prediction_config import PeptDeepSettings, WORKER, prediction_contract

PROJECT = Path(__file__).resolve().parents[1]


def resolve_path(value):
    path = Path(value).expanduser()
    return (PROJECT / path).resolve() if not path.is_absolute() else path.resolve()


def psm_manifest_dependencies(dataset_path, *, required=False):
    """Track the sidecar actually read by the PSM consumer, including aliases.

    Optional legacy SILAC sidecars enter/leave the inventory when created or
    removed, so either change invalidates a previously frozen input inventory.
    Append the suffix before resolving a dataset symlink: the consumer reads
    the alias's sidecar, not the target dataset's sidecar.
    """
    sidecar = Path(manifest_path(Path(dataset_path).expanduser()))
    if not sidecar.is_absolute():
        sidecar = PROJECT / sidecar
    if required or sidecar.exists() or sidecar.is_symlink():
        return {sidecar.resolve(): 'file'}
    return {}


def extraction_dependencies(config_path, *, include_search_results=True):
    """Return paths with expected types; inactive spectral libraries add nothing.

    Paths follow main.py's project-root working directory, including generated
    recipes. Keep a library directory as one dependency so added/removed shards
    invalidate its fingerprint as well as edits to existing shards.
    """
    config = configparser.ConfigParser()
    if not config.read(config_path):
        raise FileNotFoundError(config_path)
    if not config.has_section('input') or not config.has_section('general'):
        raise ValueError(f'extraction INI requires input/general: {config_path}')
    paths = {resolve_path(config_path): 'file'}
    for key, value in config['input'].items():
        if (key.startswith('raw_path_') or
                include_search_results and key in ('light_result_file', 'heavy_result_file')):
            if value.strip():
                paths[resolve_path(value.strip())] = 'file'
    if include_search_results and config.getint('input', 'search_engine_type', fallback=1) == 0:
        labeling = parse_heavy_type(config.get('general', 'labeling', fallback='silac'))
        paths.update(psm_manifest_dependencies(
            config['input']['light_result_file'].strip(),
            required=labeling in (HeavyType.C13, HeavyType.N15)))
    source = prediction_contract(config)['source']
    if source == 'alphapeptdeep':
        settings = PeptDeepSettings.from_config(config)
        paths[resolve_path(settings.model_zip)] = 'file'
        paths[WORKER.resolve()] = 'file'
    elif source == 'ppred':
        library = config.get('speclib', 'speclib_dir').strip()
        paths[resolve_path(library)] = 'speclib_directory'
        for key in ('speclib_fasta', 'speclib_mod'):
            value = config.get('speclib', key, fallback='').strip()
            if not value:
                raise ValueError(f'enabled [speclib] requires {key}: {config_path}')
            paths[resolve_path(value)] = 'file'
    return paths


def check_dependency(path, kind):
    """Check existence, expected type and read access without changing inputs."""
    path = Path(path)
    if kind in ('directory', 'speclib_directory'):
        if not path.is_dir():
            raise FileNotFoundError(f'expected readable directory: {path}')
        if kind == 'speclib_directory':
            for name in ('pepdata.pdb', 'pepdata.rt.predb', 'pepdata.ms2.predb'):
                check_dependency(path/name, 'file')
        files = sorted(p for p in path.rglob('*') if p.is_file())
        if not files:
            raise ValueError(f'extraction dependency directory is empty: {path}')
        for child in files:
            with child.open('rb') as stream:
                stream.read(1)
    else:
        if not path.is_file():
            raise FileNotFoundError(f'expected readable file: {path}')
        with path.open('rb') as stream:
            stream.read(1)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_fingerprint(path):
    path = Path(path)
    if path.is_dir():
        check_dependency(path, 'directory')
        return {'mode': 'directory_sha256', 'files': {
            str(child.relative_to(path)): sha256(child)
            for child in sorted(path.rglob('*')) if child.is_file()}}
    if path.suffix.lower() in ('.pfb', '.mzml', '.raw'):
        stat = path.stat()
        return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                'mode': 'immutable_raw_stat_only'}
    return {'sha256': sha256(path)}


def extraction_input_fingerprints(config_path):
    dependencies = extraction_dependencies(config_path)
    for path, kind in dependencies.items():
        check_dependency(path, kind)
    return {str(path): input_fingerprint(path) for path in sorted(dependencies)}
