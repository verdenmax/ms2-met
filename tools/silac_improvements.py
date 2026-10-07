"""Plan, preflight and resume the SILAC feature/negative-sample experiment DAG."""
from __future__ import annotations

import argparse
import configparser
from contextlib import ExitStack
import fcntl
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import shlex
import subprocess
import sys

import yaml

from tools.counterfactual_effectiveness import _atomic_json, _sha256
from tools.fragment_structure_validation import PROJECT, SEMANTICS, _load_design
from tools.extraction_dependencies import (
    check_dependency, extraction_dependencies, input_fingerprint, psm_manifest_dependencies,
)
from tools.extraction_integrity import reject_partial_extraction
from spectrum.psm_dataset_manifest import manifest_path
from spectrum.labeling import canonical_labeling_name, parse_heavy_type

SCHEMA = 'silac_improvements_v1'


def _path(value):
    path = Path(value).expanduser()
    return (PROJECT/path).resolve() if not path.is_absolute() else path.resolve()


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    keys = {'schema', 'output_root', 'inputs', 'structure_config', 'mining_config',
            'generation', 'bootstrap_reps', 'error_weight', 'synthetic_weight'}
    if not isinstance(cfg, dict) or set(cfg) != keys or cfg['schema'] != SCHEMA:
        raise ValueError('invalid SILAC pipeline config keys/schema')
    inputs = {'source_features', 'outer_manifest', 'q01_extraction_config',
              'neg20_extraction_config', 'candidate_extraction_config', 'candidate_manifest'}
    if (not isinstance(cfg['inputs'], dict) or set(cfg['inputs']) != inputs
            or not isinstance(cfg['generation'], dict)
            or set(cfg['generation']) != {'enabled', 'parent_config', 'negative_config'}):
        raise ValueError('invalid pipeline inputs/generation keys')
    paths = [cfg['output_root'], cfg['structure_config'], cfg['mining_config'],
             *cfg['inputs'].values(), cfg['generation']['parent_config'], cfg['generation']['negative_config']]
    if any(not isinstance(value, str) or not value.strip() for value in paths):
        raise ValueError('pipeline paths must be nonempty strings')
    if not isinstance(cfg['generation']['enabled'], bool):
        raise ValueError('generation.enabled must be boolean')
    if isinstance(cfg['bootstrap_reps'], bool) or not isinstance(cfg['bootstrap_reps'], int) or cfg['bootstrap_reps'] < 1:
        raise ValueError('bootstrap_reps must be a positive integer')
    for key in ('error_weight', 'synthetic_weight'):
        value = cfg[key]
        if key == 'error_weight' and value == 'balanced':
            continue
        try:
            valid = not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f'{key} must be finite and positive' + (' or balanced' if key == 'error_weight' else ''))
    return cfg


def _ini(path):
    cfg = configparser.ConfigParser()
    if not cfg.read(path):
        raise FileNotFoundError(path)
    return cfg


def stages(cfg):
    """Pure planning: no data extraction, model import, or filesystem writes."""
    root = _path(cfg['output_root'])
    inputs = {key: _path(value) for key, value in cfg['inputs'].items()}
    result = []
    def add(name, module, args, dependencies, required, outputs):
        result.append({'name': name, 'command': [sys.executable, '-m', module, *map(str, args)],
            'dependencies': dependencies, 'required': list(map(str, required)),
            'outputs': list(map(str, outputs))})
    generated = root/'generated'
    generation = cfg['generation']['enabled']
    if generation:
        add('parents', 'tools.counterfactual_parents', ['--config', generated/'parents.ini'], [],
            [_path(cfg['generation']['parent_config'])],
            [generated/'parents.json', manifest_path(generated/'parents.json'),
             generated/'parents.tsv', generated/'parents.audit.json'])
        add('negatives', 'tools.counterfactual_negatives', ['--config', generated/'negatives.ini'], ['parents'],
            [_path(cfg['generation']['negative_config'])],
            [generated/'candidates.json', manifest_path(generated/'candidates.json'),
             generated/'candidates.tsv', generated/'candidates.audit.json'])
    for name, key, extra in [('extract-q01', 'q01_extraction_config', []),
                             ('extract-neg20', 'neg20_extraction_config', []),
                             ('extract-reliability', 'neg20_extraction_config', ['--reliability']),
                             ('extract-candidates', 'candidate_extraction_config', [])]:
        source = generated/'extraction.ini' if generation and name == 'extract-candidates' else inputs[key]
        add(name, 'tools.extract_fragment_structure', ['--config', source, '--output-dir', root/name, '--resume', *extra],
            ['negatives'] if generation and name == 'extract-candidates' else [], [inputs[key]], [root/name])
    add('structure', 'tools.fragment_structure_validation', ['run', '--features', root/'extract-q01/features.csv',
        '--source-features', inputs['source_features'], '--manifest', inputs['outer_manifest'],
        '--config', _path(cfg['structure_config']), '--output-root', root/'structure'], ['extract-q01'],
        [inputs['source_features'], inputs['outer_manifest'], _path(cfg['structure_config'])], [root/'structure'])
    add('neg20', 'tools.fragment_structure_neg20', ['run', '--features', root/'extract-neg20/features.csv',
        '--reference-root', root/'structure', '--output-root', root/'neg20', '--bootstrap-reps', cfg['bootstrap_reps']],
        ['structure', 'extract-neg20'], [], [root/'neg20'])
    add('reliability', 'tools.fragment_reliability_ablation', ['run', '--features', root/'extract-reliability/features.csv',
        '--reference-root', root/'neg20', '--output-root', root/'reliability', '--bootstrap-reps', cfg['bootstrap_reps']],
        ['neg20', 'extract-reliability'], [], [root/'reliability'])
    manifest = generated/'candidates.tsv' if generation else inputs['candidate_manifest']
    add('mining', 'tools.counterfactual_mining', ['run', '--reference-root', root/'neg20',
        '--features', root/'extract-candidates/features.csv', '--manifest', manifest,
        '--config', _path(cfg['mining_config']), '--output-root', root/'mining'], ['neg20', 'extract-candidates'],
        [_path(cfg['mining_config']), *([] if generation else [manifest])], [root/'mining'])
    for study in ('augmentation', 'weighting', 'early-stopping'):
        add(study, 'tools.silac_negative_validation', ['run', '--study', study, '--reference-root', root/'neg20',
            '--output-root', root/study, '--bootstrap-reps', cfg['bootstrap_reps'], '--error-weight', cfg['error_weight'],
            '--synthetic-weight', cfg['synthetic_weight'],
            *(['--mining-root', root/'mining'] if study == 'augmentation' else [])],
            ['mining'] if study == 'augmentation' else ['neg20'], [], [root/study])
    for stage in result:
        if any(_path(p).is_relative_to(root) for p in stage['required']):
            raise ValueError('external inputs must be outside pipeline output_root')
    return result


def select_stages(plan, only=None):
    wanted = set(only or [s['name'] for s in plan])
    by_name = {s['name']: s for s in plan}
    if wanted-set(by_name):
        raise ValueError(f'unknown pipeline stages: {sorted(wanted-set(by_name))}')
    pending = list(wanted)
    while pending:
        name = pending.pop()
        for dep in by_name[name]['dependencies']:
            if dep not in wanted:
                wanted.add(dep)
                pending.append(dep)
    return [s for s in plan if s['name'] in wanted]


def stage_dependency_inventory(stage, cfg):
    """Read nested recipes too, so preflight catches missing spectra and FASTAs."""
    paths = {Path(value): 'file' for value in stage['required']}
    for path in list(paths):
        if not path.is_file():
            continue
        # Recipes are selected by stage semantics, matching the execution
        # entrypoints; ConfigParser accepts .cfg/.INI and extensionless files.
        if stage['name'].startswith('extract-') or stage['name'] in ('parents', 'negatives'):
            ini = _ini(path)
            if stage['name'].startswith('extract-'):
                if not ini.has_section('input') or not ini.has_section('general'):
                    raise ValueError(f'extraction INI requires input/general: {path}')
                if ini.getint('general', 'feature_type', fallback=0) != 0:
                    raise ValueError('pipeline requires single-candidate extraction')
                generated = cfg['generation']['enabled'] and stage['name'] == 'extract-candidates'
                paths.update(extraction_dependencies(path, include_search_results=not generated))
            else:
                section = 'counterfactual_parents' if stage['name'] == 'parents' else 'counterfactual'
                keys = ('input_psms', 'raw_split_table') if stage['name'] == 'parents' else ('target_fasta', 'contaminant_fasta')
                for key in keys:
                    value = ini[section].get(key, '').strip()
                    if not value and key == 'contaminant_fasta':
                        continue
                    if not value:
                        raise ValueError(f'{section}.{key} is required')
                    paths[_path(value)] = 'file'
                if stage['name'] == 'parents':
                    paths.update(psm_manifest_dependencies(ini[section]['input_psms']))
        if stage['name'] == 'structure' and path == _path(cfg['structure_config']):
            _, template = _load_design(path)
            paths[template] = 'file'
    return paths


def stage_inputs(stage, cfg):
    return sorted(stage_dependency_inventory(stage, cfg))


def _recipe_details(stage, cfg, names):
    """Check inexpensive recipe semantics using the production readers."""
    name = stage['name']
    if name.startswith('extract-'):
        path = Path(stage['required'][0])
        if not path.is_file():
            return {}
        ini = _ini(path)
        labeling = canonical_labeling_name(parse_heavy_type(ini.get('general', 'labeling', fallback='silac')))
        if cfg['generation']['enabled'] and name == 'extract-candidates' and labeling != 'silac':
            raise ValueError('generated C/K/L candidates require SILAC extraction')
        return {'labeling': labeling}
    if name in ('parents', 'negatives'):
        path = Path(stage['required'][0])
        if not path.is_file():
            return {}
        from tools import counterfactual_parents, counterfactual_negatives
        module = counterfactual_parents if name == 'parents' else counterfactual_negatives
        job = module.load_job(str(path))
        settings = job.prepare if name == 'parents' else job.build
        module._validate_config(settings)
        details = {'labeling': canonical_labeling_name(settings.labeling),
                   'dataset_split': settings.dataset_split}
        if name == 'negatives':
            if 'mining' in names and not settings.include_parent_positives:
                raise ValueError('mining requires include_parent_positives=true to extract parent observations')
            details.update(max_parents=job.max_parents, local_strategy=settings.local_strategy,
                local_candidate_pool_size=settings.local_candidate_pool_size, generator_counts={
                module.SOURCE_COMPOSITION_SHUFFLE: settings.composition_shuffle_per_parent,
                module.SOURCE_KR_POSITION_SHUFFLE: settings.kr_position_shuffle_per_parent,
                module.SOURCE_LOCAL_MASS_GAP: settings.local_denovo_per_parent})
        return details
    if name == 'mining' and _path(cfg['mining_config']).is_file():
        from tools.counterfactual_mining import read_config
        settings = read_config(_path(cfg['mining_config']))
        return {'candidate_source': settings['candidate_source'], 'mining_folds': settings['mining_folds']}
    if name == 'structure' and _path(cfg['structure_config']).is_file():
        _, path = _load_design(_path(cfg['structure_config']))
        if not path.is_file():
            return {}
        template = yaml.safe_load(path.read_text())
        training, data, model = template['training'], template['data'], template['model']
        if training.get('cv_folds', 5) != 5:
            raise ValueError('Q/D/S validation requires five inner members')
        from tools.spec_trainer.src.fit_policy import fit_weights, early_stopping_evaluator
        fit_weights([0, 1], [False, False], training, model)
        early_stopping_evaluator(training.get('early_stopping_metric', 'configured'))
        if names & {'augmentation', 'weighting', 'early-stopping'}:
            if (model['type'] != 'lightgbm' or data.get('member_fit_augmentation_files') is not None
                    or training.get('fit_error_weight', 1) != 1
                    or training.get('synthetic_weight', 1) != 1
                    or training.get('early_stopping_metric', 'configured') != 'configured'):
                raise ValueError('intervention studies require an unmodified LightGBM reference template')
            fit_weights([0, 1], [False, False], {
                'fit_error_weight': cfg['error_weight'] if 'weighting' in names else 1,
                'synthetic_weight': cfg['synthetic_weight'] if 'augmentation' in names else 1}, model)
        return {'inner_members': 5, 'model_type': model['type']}
    return {}


def preflight(cfg, plan):
    checks = []
    names = {s['name'] for s in plan}
    for stage in plan:
        try:
            required = stage_dependency_inventory(stage, cfg)
            if 'output_root' in cfg and any(p.resolve().is_relative_to(_path(cfg['output_root'])) for p in required):
                raise ValueError('external and nested inputs must be outside pipeline output_root')
            details = _recipe_details(stage, cfg, names)
            missing, unreadable = [], []
            for path, kind in required.items():
                try:
                    check_dependency(path, kind)
                except FileNotFoundError:
                    missing.append(str(path))
                except (OSError, ValueError) as exc:
                    unreadable.append({'path': str(path), 'error': str(exc)})
            checks.append({'stage': stage['name'], 'missing': missing,
                           'unreadable': unreadable, 'recipe': details,
                           'status': 'missing_inputs' if missing or unreadable else 'ready_after_dependencies'})
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError,
                configparser.Error, yaml.YAMLError) as exc:
            checks.append({'stage': stage['name'], 'status': 'invalid_config', 'error': str(exc)})
    for field in ('labeling', 'dataset_split'):
        values = {c.get('recipe', {}).get(field) for c in checks} - {None}
        if len(values) > 1:
            for check in checks:
                if field in check.get('recipe', {}):
                    check.update(status='invalid_config', error=f'inconsistent {field} across selected stages: {sorted(values)}')
    generators = next((c.get('recipe', {}).get('generator_counts') for c in checks
                       if c['stage'] == 'negatives'), None)
    if generators is not None:
        for check in checks:
            source = check.get('recipe', {}).get('candidate_source')
            if source is not None and generators.get(source, 0) == 0:
                check.update(status='invalid_config', error=f'mining source is disabled in generator: {source}')
    dependencies = ['numpy', 'pandas', 'yaml', 'sklearn', 'lightgbm', 'pyteomics']
    modules, module_errors = {}, {}
    for name in dependencies:
        try:
            importlib.import_module(name)
            modules[name] = True
        except (ImportError, OSError) as exc:
            modules[name], module_errors[name] = False, str(exc)
    return {**SEMANTICS, 'schema': SCHEMA, 'checks': checks, 'modules': modules, 'module_errors': module_errors,
            'ready': all(c['status'] == 'ready_after_dependencies' for c in checks) and all(modules.values()),
            'note': 'Read-only preflight. Does not prove extraction quality or empirical improvement.'}


def _materialize_generation(cfg, names):
    if not cfg['generation']['enabled']:
        return
    folder = _path(cfg['output_root'])/'generated'
    folder.mkdir(parents=True, exist_ok=True)
    for name, key, section, prefix in [('parents', 'parent_config', 'counterfactual_parents', 'parents'),
                                       ('negatives', 'negative_config', 'counterfactual', 'candidates')]:
        if name not in names:
            continue
        ini = _ini(_path(cfg['generation'][key]))
        for option, suffix in [('output_psms', '.json'), ('output_manifest', '.tsv'), ('output_audit', '.audit.json')]:
            ini.set(section, option, str(folder/f'{prefix}{suffix}'))
        if name == 'negatives': ini.set(section, 'parents', str(folder/'parents.json'))
        with (folder/f'{name}.ini').open('w') as handle: ini.write(handle)
    if 'extract-candidates' in names:
        ini = _ini(_path(cfg['inputs']['candidate_extraction_config']))
        ini.set('input', 'light_result_file', str(folder/'candidates.json'))
        ini.set('input', 'search_engine_type', '0')
        ini.remove_option('input', 'heavy_result_file')
        with (folder/'extraction.ini').open('w') as handle: ini.write(handle)


def _input_fingerprint(path):
    return input_fingerprint(path)


def _outputs(stage):
    paths = []
    for value in stage['outputs']:
        path = Path(value)
        if not path.exists(): raise FileNotFoundError(f'stage produced no expected output: {path}')
        if stage['name'].startswith('extract-'):
            reject_partial_extraction(path/'features.csv')
        paths.extend(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else paths.append(path)
    if not paths: raise ValueError(f'empty stage output: {stage["name"]}')
    return {str(p): _sha256(p) for p in sorted(paths)}


def _runtime_versions():
    versions = {'python': platform.python_version()}
    for package in ('numpy', 'pandas', 'scikit-learn', 'lightgbm', 'pyteomics', 'PyYAML'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _code_sha256():
    code = {str(p.relative_to(PROJECT)): _sha256(p)
            for folder in ('tools', 'workflows', 'spectrum', 'utils', 'config', 'constant')
            for p in sorted((PROJECT/folder).rglob('*.py'))}
    code['main.py'] = _sha256(PROJECT/'main.py')
    return code


def _verify_state_header(state, cfg, code, runtime):
    if (not isinstance(state, dict) or state.get('schema') != SCHEMA
            or any(state.get(k) != v for k, v in SEMANTICS.items())):
        raise ValueError('incompatible pipeline schema or metric semantics')
    if not isinstance(state.get('stages'), dict):
        raise ValueError('invalid pipeline stage inventory')
    if state.get('config') != cfg or state.get('code_sha256') != code or state.get('runtime_versions') != runtime:
        raise ValueError('pipeline config/code changed or runtime differs; choose a new output_root')


def verify_pipeline(cfg, plan):
    """Read-only acceptance of all selected stages, including dependencies.

    This verifies the frozen run and reports incompleteness; it never creates
    locks, materializes recipes, retrains, or rewrites research summaries.
    """
    root = _path(cfg['output_root'])
    report = {**SEMANTICS, 'schema': SCHEMA, 'output_root': str(root),
              'complete': False, 'checks': [], 'note': 'Integrity verification, not evidence of empirical improvement.'}
    state_file = root/'pipeline_state.json'
    if not state_file.exists():
        return {**report, 'status': 'not_started', 'checks': [
            {'stage': s['name'], 'status': 'not_started'} for s in plan]}
    try:
        with ExitStack() as stack:
            # Existing stable lock files are read without creating output dirs.
            locks = {root/'.pipeline.lock'}
            for stage in plan:
                folder = root/stage['name']
                locks.update(p for p in (folder/'.training.lock', folder/'.mining.lock',
                             root/f'.{stage["name"]}.extraction.lock') if p.exists())
                if (folder/'.train.lock').exists():
                    raise ValueError(f'legacy training lock requires inspection: {folder}')
            for path in sorted(locks):
                handle = stack.enter_context(path.open('r'))
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            state = json.loads(state_file.read_text())
            _verify_state_header(state, cfg, _code_sha256(), _runtime_versions())
            verified = set()
            for stage in plan:
                name = stage['name']
                previous = state['stages'].get(name)
                check = {'stage': name, 'status': 'not_started' if previous is None else previous['status']}
                if previous is not None and previous['status'] == 'complete':
                    try:
                        if set(stage['dependencies']) - verified:
                            raise ValueError('selected dependencies are not verified complete')
                        if previous['inputs'] != {str(p): _input_fingerprint(p) for p in stage_inputs(stage, cfg)}:
                            raise ValueError('stage inputs changed')
                        if previous['outputs'] != _outputs(stage):
                            raise ValueError('stage artifacts changed')
                        check['status'] = 'verified'
                        verified.add(name)
                    except (OSError, ValueError, KeyError, TypeError, configparser.Error, yaml.YAMLError) as exc:
                        check.update(status='invalid', error=str(exc))
                report['checks'].append(check)
            report.update(complete=bool(plan) and len(verified) == len(plan),
                          n_verified=len(verified), n_selected=len(plan))
            report['status'] = 'verified' if report['complete'] else 'incomplete_or_invalid'
    except BlockingIOError:
        report.update(status='busy', error='a selected pipeline stage is still running')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report.update(status='invalid', error=str(exc))
    return report


def run(cfg, plan):
    report = preflight(cfg, plan)
    if not report['ready']:
        raise ValueError('pipeline prerequisites missing/invalid; run preflight for the complete list')
    root = _path(cfg['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    # Children inherit this lock so an orphan generator still excludes retries
    # after the wrapper is killed. It releases when all holders have exited.
    with (root/'.pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_file = root/'pipeline_state.json'
        code = _code_sha256()
        runtime = _runtime_versions()
        state = json.loads(state_file.read_text()) if state_file.exists() else {
            **SEMANTICS, 'schema': SCHEMA, 'config': cfg, 'code_sha256': code,
            'runtime_versions': runtime, 'stages': {}}
        _verify_state_header(state, cfg, code, runtime)
        _materialize_generation(cfg, {s['name'] for s in plan})
        for stage in plan:
            name = stage['name']
            inputs = {str(p): _input_fingerprint(p) for p in stage_inputs(stage, cfg)}
            previous = state['stages'].get(name)
            if previous and previous['inputs'] != inputs:
                raise ValueError(f'stage inputs changed: {name}; choose a new output_root')
            if previous and previous['status'] == 'complete':
                if _outputs(stage) != previous['outputs']:
                    raise ValueError(f'completed stage artifacts changed: {name}')
                print(f'Skip verified stage: {name}', flush=True)
                continue
            if not previous and any(Path(p).exists() for p in stage['outputs']):
                raise FileExistsError(f'unowned existing outputs for {name}; choose a new output_root')
            if previous and name in ('parents', 'negatives'):
                # Include the chemistry sidecar when discarding partial outputs.
                for output in stage['outputs']:
                    Path(output).unlink(missing_ok=True)
            state['stages'][name] = {'status': 'running', 'inputs': inputs}
            _atomic_json(state_file, state)
            log = root/f'{name}.log'
            print(f'Run {name}; log: {log}', flush=True)
            try:
                with log.open('w') as stream:
                    subprocess.run(stage['command'], cwd=PROJECT, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True,
                                   pass_fds=(handle.fileno(),))
                if inputs != {str(p): _input_fingerprint(p) for p in stage_inputs(stage, cfg)}:
                    raise ValueError(f'inputs changed while running: {name}')
                state['stages'][name].update(status='complete', outputs=_outputs(stage))
            except Exception as exc:
                state['stages'][name].update(status='failed', error=str(exc))
                _atomic_json(state_file, state)
                raise
            _atomic_json(state_file, state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'preflight', 'run', 'status', 'verify'])
    parser.add_argument('--config', type=Path, default=PROJECT/'config/silac_improvements.yaml')
    parser.add_argument('--only', nargs='+', help='selected stages plus their dependencies')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    plan = select_stages(stages(cfg), args.only)
    if args.command == 'plan':
        print(json.dumps({**SEMANTICS, 'schema': SCHEMA, 'stages': [
            {**s, 'shell_command': shlex.join(s['command'])} for s in plan]}, indent=2))
    elif args.command == 'preflight':
        report = preflight(cfg, plan)
        print(json.dumps(report, indent=2))
        return 0 if report['ready'] else 2
    elif args.command == 'status':
        path = _path(cfg['output_root'])/'pipeline_state.json'
        print(path.read_text() if path.exists() else json.dumps({'status': 'not_started'}))
    elif args.command == 'verify':
        report = verify_pipeline(cfg, plan)
        print(json.dumps(report, indent=2))
        return 0 if report['complete'] else 2
    else:
        run(cfg, plan)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
