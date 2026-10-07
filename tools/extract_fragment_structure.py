"""Run ordinary full-cohort extraction with additive Q/D/S features.

Uses the source config's original input JSON and extraction settings, writes
to a separate run directory, and never substitutes the 130 reviewed FNs for
the full input population. Existing completed features are not overwritten.
"""
import argparse
import configparser
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from tools.extraction_dependencies import extraction_input_fingerprints
from tools.extraction_integrity import reject_partial_extraction


PROJECT = Path(__file__).resolve().parents[1]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _implementation_fingerprints():
    # Include local extraction implementation/config resources without reading
    # enormous raw spectra on each resume. Raw inputs remain immutable inputs.
    paths = {PROJECT/'main.py', Path(__file__).resolve(),
             PROJECT/'tools/extraction_dependencies.py', PROJECT/'tools/extraction_integrity.py'}
    for folder in ('workflows', 'spectrum', 'utils', 'config', 'constant'):
        paths.update((PROJECT/folder).rglob('*.py'))
    return {str(p): _sha256(p) for p in sorted(paths)}


def _extraction_fingerprints(config_path):
    return {'implementation': _implementation_fingerprints(),
            'inputs': extraction_input_fingerprints(config_path)}


def _atomic_json(path, value):
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(temporary, path)


def verify_completed_run(config_path, output_dir, *, reliability=False):
    config_path, output_dir = _path(config_path), _output_path(output_dir)
    reject_partial_extraction(output_dir/'features.csv')
    audit = json.loads((output_dir/'structure_extraction.json').read_text())
    if (audit.get('schema') != 'fragment_structure_extraction_v2'
            or audit.get('status') != 'complete'
            or audit.get('include_reliability', False) != reliability
            or audit.get('source_config_sha256') != _sha256(config_path)
            or audit.get('run_config_sha256') != _sha256(output_dir/'config.ini')
            or audit.get('features_sha256') != _sha256(output_dir/'features.csv')
            or audit.get('input_code_sha256') != _extraction_fingerprints(config_path)):
        raise ValueError('completed Q/D/S extraction differs from its frozen inputs; choose a new output directory')
    accounting_path = output_dir/'features.csv.extraction_audit.json'
    if (not accounting_path.is_file()
            or audit.get('producer_accounting_sha256') != _sha256(accounting_path)):
        raise ValueError('completed extraction accounting differs from its frozen inputs')
    _validate_accounting(json.loads(accounting_path.read_text()), audit.get('n_rows'))
    return audit


def _validate_accounting(accounting, n_rows):
    if (accounting.get('schema') != 'extraction_accounting_v1'
            or accounting.get('status') != 'complete'
            or accounting.get('n_output') != n_rows
            or accounting.get('n_failed_or_unreturned') != 0
            or accounting.get('n_skipped_unknown_raw') != 0
            or accounting.get('pool_broken') is not False
            or accounting.get('n_scheduled') != accounting.get('n_accounted')
            or accounting.get('n_scheduled') != accounting.get('n_successful_before_postfilter')
            or n_rows is None
            or n_rows + accounting.get('n_filtered_heavy_out_of_range', -1)
                != accounting.get('n_successful_before_postfilter')):
        raise ValueError('producer extraction accounting is incomplete or inconsistent')


def _verify_owned_attempt(config_path, output_dir, *, reliability):
    audit_path = output_dir/'structure_extraction.json'
    if output_dir.is_symlink() or not audit_path.is_file():
        raise ValueError(f'unowned extraction output: {output_dir}; choose a new output directory')
    audit = json.loads(audit_path.read_text())
    if (audit.get('schema') != 'fragment_structure_extraction_v2'
            or not audit.get('attempt_id')
            or audit.get('source_config') != str(config_path)
            or audit.get('source_config_sha256') != _sha256(config_path)
            or audit.get('run_config') != str(output_dir/'config.ini')
            or audit.get('features') != str(output_dir/'features.csv')
            or audit.get('include_reliability') != reliability
            or audit.get('implementation_sha256') != _implementation_fingerprints()):
        raise ValueError('extraction attempt differs from its frozen inputs or ownership; choose a new output directory')
    config = output_dir/'config.ini'
    if (config.exists() and audit.get('run_config_sha256') != _sha256(config)
            or not config.exists() and audit.get('status') != 'prepared'):
        raise ValueError('extraction run config changed or disappeared; choose a new output directory')
    if ('input_code_sha256' in audit
            and audit['input_code_sha256'] != _extraction_fingerprints(config_path)):
        raise ValueError('extraction attempt inputs changed; choose a new output directory')
    return audit


def resume_run(config_path, output_dir, *, reliability=False):
    """Reuse complete attempts; quarantine only verified-owned incomplete ones."""
    config_path, output_dir = _path(config_path), _output_path(output_dir)
    if not output_dir.exists():
        return False
    audit_path = output_dir/'structure_extraction.json'
    if audit_path.is_file() and json.loads(audit_path.read_text()).get('status') == 'complete':
        verify_completed_run(config_path, output_dir, reliability=reliability)
        return True
    audit = _verify_owned_attempt(config_path, output_dir, reliability=reliability)
    if audit.get('status') not in ('prepared', 'running', 'failed'):
        raise ValueError('unknown extraction attempt status; choose a new output directory')
    archive = output_dir.parent/f'.{output_dir.name}.incomplete-attempts'
    if archive.is_symlink():
        raise ValueError(f'unsafe extraction quarantine: {archive}')
    archive.mkdir(exist_ok=True)
    destination = archive/f'{audit["attempt_id"]}-{uuid.uuid4().hex}'
    output_dir.rename(destination)
    print(f'Preserved incomplete extraction: {destination}', flush=True)
    return False


def _path(value):
    p=Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (PROJECT/p).resolve()


def _output_path(value):
    path = Path(value).expanduser()
    path = path if path.is_absolute() else PROJECT/path
    if path.is_symlink():
        raise ValueError(f'extraction output must not be a symbolic link: {path}')
    return path.resolve()


def prepare_run(config_path: Path, output_dir: Path, *, reliability=False) -> tuple[Path,Path]:
    config_path,output_dir=_path(config_path),_output_path(output_dir)
    config=configparser.ConfigParser()
    if not config.read(config_path):
        raise FileNotFoundError(f'Cannot read extraction config: {config_path}')
    if not config.has_section('input') or not config.has_section('general'):
        raise ValueError('Extraction config requires [input] and [general]')
    if config.getint('general','feature_type',fallback=0)!=0:
        raise ValueError('Q/D/S extraction requires single-candidate feature_type=0')
    if (output_dir/'features.csv').exists():
        raise FileExistsError(f'Completed output already exists: {output_dir / "features.csv"}; choose a new output directory')
    result=output_dir/'features.csv'
    run_config=output_dir/'config.ini'
    if run_config==config_path or result==_path(config.get('general','result_file',fallback='runs/features.csv')):
        raise ValueError('Q/D/S run must use a separate output directory')
    config.set('general','feature_type','0')
    config.set('general','fragment_structure_features','true')
    config.set('general','fragment_reliability_features',str(reliability).lower())
    config.set('general','result_file',str(result))
    config.set('general','work_directory',str(output_dir/'workspace'))
    text = io.StringIO()
    config.write(text)
    contents = text.getvalue()
    if output_dir.exists() and any(output_dir.iterdir()):
        audit = _verify_owned_attempt(config_path, output_dir, reliability=reliability)
        if audit['status'] != 'prepared':
            raise ValueError('unfinished extraction exists; use --resume')
        if audit['run_config_sha256'] != hashlib.sha256(contents.encode()).hexdigest():
            raise ValueError('prepared run config differs; choose a new output directory')
        if not run_config.exists():
            run_config.write_text(contents, encoding='utf-8')
        return run_config,result
    output_dir.mkdir(parents=True,exist_ok=True)
    _atomic_json(output_dir/'structure_extraction.json', {
        'schema':'fragment_structure_extraction_v2','status':'prepared',
        'attempt_id':uuid.uuid4().hex,
        'include_reliability':reliability,
        'source_config':str(config_path),
        'source_config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'run_config':str(run_config),'features':str(result),
        'run_config_sha256':hashlib.sha256(contents.encode()).hexdigest(),
        'implementation_sha256':_implementation_fingerprints(),
        'input_selection':'unchanged source input and existing postfilters; no Q/D/S quality filter',
        'relative_input_paths_base':str(PROJECT),
        'note':'Feature extraction only; frozen experiment groups must be joined before ablation training.',
    })
    run_config.write_text(contents, encoding='utf-8')
    return run_config,result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('runs/baseline_2da_clean/config.ini'))
    p.add_argument('--output-dir',type=Path,default=Path('runs/baseline_2da_structure'))
    p.add_argument('--prepare-only',action='store_true',help='Write reviewable run config without starting extraction')
    p.add_argument('--resume',action='store_true',help='Reuse verified completion or preserve and retry an owned incomplete extraction')
    p.add_argument('--reliability',action='store_true',help='Also extract R on the unchanged QDS main group')
    args=p.parse_args(argv)
    output = _output_path(args.output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stable sibling lock survives output-directory quarantine. A live producer
    # must never have its workspace renamed by another standalone --resume.
    import fcntl
    with (output.parent/f'.{output.name}.extraction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args, lock_fd=lock.fileno())


def _run(args, *, lock_fd):
    if args.resume and resume_run(args.config, args.output_dir, reliability=args.reliability):
        print(f'Skip verified Q/D/S extraction: {_path(args.output_dir)}', flush=True)
        return
    config,result=prepare_run(args.config,args.output_dir,reliability=args.reliability)
    print(f'Q/D/S config: {config}\nOutput: {result}',flush=True)
    if args.prepare_only:
        return
    audit_path=result.parent/'structure_extraction.json'
    audit=json.loads(audit_path.read_text());audit['status']='running'
    audit['input_code_sha256'] = _extraction_fingerprints(_path(args.config))
    audit['run_config_sha256'] = _sha256(config)
    _atomic_json(audit_path, audit)
    try:
        subprocess.run([sys.executable,str(PROJECT/'main.py'),
                        '--configpath',str(config),'--logpath',str(result.parent/'extract.log')],
                       cwd=PROJECT,check=True,pass_fds=(lock_fd,))
        reject_partial_extraction(result)
        import pandas as pd
        rows=pd.read_csv(result,usecols=['fragment_structure_valid','fragment_structure_status'])
        if args.reliability:
            from workflows.fragment_reliability import FEATURE_NAMES, STATUS_COLUMNS, VERSION
            reliability_rows = pd.read_csv(result,usecols=[*FEATURE_NAMES,*STATUS_COLUMNS])
            if (not reliability_rows.fragment_reliability_version.eq(VERSION).all()
                    or not reliability_rows.fragment_reliability_valid.equals(rows.fragment_structure_valid)
                    or not reliability_rows.fragment_reliability_status.equals(rows.fragment_structure_status)):
                raise ValueError('R extraction availability/version differs from QDS')
            audit.update(n_reliability_available=int(reliability_rows.fragment_reliability_valid.eq(1).sum()),
                         reliability_status_counts=reliability_rows.fragment_reliability_status.value_counts(dropna=False).to_dict())
        if (audit['input_code_sha256'] != _extraction_fingerprints(_path(args.config))
                or audit['run_config_sha256'] != _sha256(config)):
            raise ValueError('extraction inputs or implementation changed while running')
        audit.update(n_rows=len(rows),
                     n_structure_available=int(rows.fragment_structure_valid.eq(1).sum()),
                     structure_status_counts=rows.fragment_structure_status.value_counts(dropna=False).to_dict(),
                     features_sha256=_sha256(result))
        accounting = result.with_name(result.name+'.extraction_audit.json')
        audit['extraction_accounting'] = json.loads(accounting.read_text())
        _validate_accounting(audit['extraction_accounting'], len(rows))
        audit['producer_accounting_sha256'] = _sha256(accounting)
        audit['status'] = 'complete'
    except BaseException as exc:
        audit.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        _atomic_json(audit_path, audit)


if __name__=='__main__':main()
