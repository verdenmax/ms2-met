"""Fail before expensive extraction; accept only intact, completed experiments."""
import fcntl
import json
from pathlib import Path

import pytest
import yaml

from tools import silac_improvements as pipeline
from tests.test_silac_improvements import config, parent_plan
from tests.test_extraction_integrity_resume import recipe
from tests.test_fragment_structure_validation import inputs


@pytest.mark.parametrize('key,value', [
    ('error_weight', 0), ('error_weight', -1), ('error_weight', True),
    ('error_weight', 'NaN'), ('error_weight', None), ('error_weight', []),
    ('synthetic_weight', float('inf')), ('synthetic_weight', 'balanced'),
    ('synthetic_weight', False), ('inputs', None), ('generation', []),
    ('output_root', ''), ('mining_config', 3),
])
def test_invalid_pipeline_settings_fail_before_any_output(tmp_path, key, value):
    cfg = config(tmp_path)
    cfg[key] = value
    path = tmp_path/'pipeline.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        pipeline.load_config(path)
    assert not (tmp_path/'output').exists()


def test_bad_mining_recipe_is_reported_before_extraction(tmp_path):
    cfg = config(tmp_path)
    path = tmp_path/'mining.yaml'
    settings = yaml.safe_load(pipeline._path(cfg['mining_config']).read_text())
    settings['candidate_source'] = 'unknown_generator'
    path.write_text(yaml.safe_dump(settings))
    cfg['mining_config'] = str(path)
    stage = next(s for s in pipeline.stages(cfg) if s['name'] == 'mining')
    check = pipeline.preflight(cfg, [stage])['checks'][0]
    assert check['status'] == 'invalid_config' and 'candidate_source' in check['error']
    assert not Path(cfg['output_root']).exists()


@pytest.mark.parametrize('change', ['folds', 'preweighted', 'implicit_weight'])
def test_training_template_incompatibility_is_reported_early(tmp_path, change):
    data = inputs(tmp_path)
    cfg = config(tmp_path)
    cfg['structure_config'] = str(data['config'])
    cfg['inputs'].update(source_features=str(data['source_features']), outer_manifest=str(data['manifest']))
    template_path = tmp_path/'template.yaml'
    template = yaml.safe_load(template_path.read_text())
    if change == 'folds':
        template['training']['cv_folds'] = 4
    elif change == 'preweighted':
        template['training']['fit_error_weight'] = 2
    else:
        template['model']['params']['is_unbalance'] = True
    template_path.write_text(yaml.safe_dump(template))
    plan = [s for s in pipeline.stages(cfg) if s['name'] in ('structure', 'weighting')]
    report = pipeline.preflight(cfg, plan)
    assert not report['ready']
    assert report['checks'][0]['stage'] == 'structure'
    assert report['checks'][0]['status'] == 'invalid_config'
    assert not Path(cfg['output_root']).exists()


def test_preflight_rejects_mixed_labeling_and_nested_inputs_inside_output(tmp_path):
    cfg = config(tmp_path)
    source = recipe(tmp_path)
    other = tmp_path/'n15.ini'
    other.write_text(source.read_text()+'labeling=n15\n')
    cfg['inputs'].update(q01_extraction_config=str(source), neg20_extraction_config=str(other))
    plan = pipeline.select_stages(pipeline.stages(cfg), ['extract-q01', 'extract-neg20'])
    report = pipeline.preflight(cfg, plan)
    assert all(c['status'] == 'invalid_config' and 'inconsistent labeling' in c['error'] for c in report['checks'])
    source.write_text(source.read_text().replace(str(tmp_path/'psms.json'), str(Path(cfg['output_root'])/'input.json')))
    report = pipeline.preflight(cfg, plan[:1])
    assert 'outside pipeline output_root' in report['checks'][0]['error']
    assert not Path(cfg['output_root']).exists()


def test_generator_recipe_rejects_unsupported_labeling_and_accepts_optional_contaminants(tmp_path):
    cfg, plan = parent_plan(tmp_path)
    path = Path(cfg['generation']['parent_config'])
    source = pipeline._ini(path)
    source['counterfactual_parents']['labeling'] = 'n15'
    with path.open('w') as handle:
        source.write(handle)
    check = pipeline.preflight(cfg, plan)['checks'][0]
    assert check['status'] == 'invalid_config' and 'SILAC only' in check['error']
    negative_path = tmp_path/'negative.ini'
    negative = pipeline._ini(pipeline._path(cfg['generation']['negative_config']))
    negative['counterfactual']['contaminant_fasta'] = ''
    fasta = tmp_path/'target.fasta'
    fasta.write_text('>target\nPEPTIDEK\n')
    negative['counterfactual']['target_fasta'] = str(fasta)
    with negative_path.open('w') as handle:
        negative.write(handle)
    cfg['generation']['negative_config'] = str(negative_path)
    stage = next(s for s in pipeline.stages(cfg) if s['name'] == 'negatives')
    check = pipeline.preflight(cfg, [stage])['checks'][0]
    assert check['status'] == 'ready_after_dependencies'


def test_materialized_candidates_always_use_json_reader(tmp_path):
    cfg = config(tmp_path)
    cfg['generation']['enabled'] = True
    source = recipe(tmp_path)
    source.write_text(source.read_text().replace('[input]', '[input]\nsearch_engine_type=1'))
    original = source.read_bytes()
    cfg['inputs']['candidate_extraction_config'] = str(source)
    pipeline._materialize_generation(cfg, {'extract-candidates'})
    generated = pipeline._ini(Path(cfg['output_root'])/'generated/extraction.ini')
    assert generated.getint('input', 'search_engine_type') == 0
    assert generated['input']['light_result_file'].endswith('/generated/candidates.json')
    assert source.read_bytes() == original


@pytest.mark.parametrize('problem', ['disabled_source', 'missing_parents'])
def test_preflight_reports_incompatible_generation_before_mining(tmp_path, problem):
    cfg = config(tmp_path)
    cfg['generation']['enabled'] = True
    ini = pipeline._ini(pipeline._path(cfg['generation']['negative_config']))
    if problem == 'disabled_source':
        ini['counterfactual']['local_denovo_per_parent'] = '0'
    else:
        ini['counterfactual']['include_parent_positives'] = 'false'
    path = tmp_path/'negatives.ini'
    with path.open('w') as handle:
        ini.write(handle)
    cfg['generation']['negative_config'] = str(path)
    plan = [s for s in pipeline.stages(cfg) if s['name'] in ('negatives', 'mining')]
    checks = pipeline.preflight(cfg, plan)['checks']
    if problem == 'disabled_source':
        assert checks[0]['recipe']['max_parents'] == 5000
        assert checks[1]['status'] == 'invalid_config' and 'source is disabled' in checks[1]['error']
    else:
        assert checks[0]['status'] == 'invalid_config' and 'include_parent_positives=true' in checks[0]['error']
        # Standalone generation still supports omitting parents when no mining is planned.
        standalone = pipeline.preflight(cfg, plan[:1])['checks'][0]
        assert standalone['status'] != 'invalid_config'


def fixture_pipeline(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    source = tmp_path/'source.csv'
    source.write_text('frozen input')
    root = Path(cfg['output_root'])
    stage = {'name': 'fixture', 'required': [str(source)], 'dependencies': [],
             'outputs': [str(root/'result.csv')], 'command': ['fixture']}
    monkeypatch.setattr(pipeline, 'preflight', lambda *args: {'ready': True})
    monkeypatch.setattr(pipeline.subprocess, 'run', lambda *a, **k: (root/'result.csv').write_text('complete'))
    pipeline.run(cfg, [stage])
    return cfg, stage, root


def test_verify_is_read_only_and_requires_all_selected_dependencies(tmp_path, monkeypatch):
    cfg, stage, root = fixture_pipeline(tmp_path, monkeypatch)
    before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}
    monkeypatch.setattr(pipeline.subprocess, 'run', lambda *a, **k: pytest.fail('verify must not execute'))
    result = pipeline.verify_pipeline(cfg, [stage])
    assert result['complete'] and result['checks'] == [{'stage': 'fixture', 'status': 'verified'}]
    assert result['metric_semantics'] == 'error_identification_positive_v1'
    after = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}
    assert before == after
    later = {**stage, 'name': 'later', 'dependencies': ['fixture']}
    result = pipeline.verify_pipeline(cfg, [stage, later])
    assert not result['complete'] and result['checks'][-1]['status'] == 'not_started'
    (tmp_path/'source.csv').write_text('changed')
    result = pipeline.verify_pipeline(cfg, [stage])
    assert not result['complete'] and result['checks'][0]['error'] == 'stage inputs changed'


@pytest.mark.parametrize('change', ['artifact', 'missing_artifact', 'legacy', 'runtime', 'incomplete', 'dependency', 'malformed'])
def test_verify_rejects_incomplete_or_changed_runs(tmp_path, monkeypatch, change):
    cfg, stage, root = fixture_pipeline(tmp_path, monkeypatch)
    state_file = root/'pipeline_state.json'
    state = json.loads(state_file.read_text())
    if change == 'artifact':
        (root/'result.csv').write_text('tampered')
    elif change == 'missing_artifact':
        (root/'result.csv').unlink()
    elif change == 'legacy':
        state.pop('metric_semantics')
    elif change == 'runtime':
        state['runtime_versions'] = {}
    elif change == 'incomplete':
        state['stages']['fixture']['status'] = 'running'
    elif change == 'dependency':
        stage['dependencies'] = ['unfinished']
    else:
        state = []
    state_file.write_text(json.dumps(state))
    result = pipeline.verify_pipeline(cfg, [stage])
    assert not result['complete']
    assert result['status'] in ('invalid', 'incomplete_or_invalid')


@pytest.mark.parametrize('lock_name', ['.pipeline.lock', 'fixture/.training.lock', 'fixture/.mining.lock', '.fixture.extraction.lock'])
def test_verify_reports_active_writers_without_touching_outputs(tmp_path, monkeypatch, lock_name):
    cfg, stage, root = fixture_pipeline(tmp_path, monkeypatch)
    path = root/lock_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = pipeline.verify_pipeline(cfg, [stage])
        assert result['status'] == 'busy' and not result['complete']
        assert (root/'result.csv').read_text() == 'complete'


def test_verify_cli_reports_not_started_without_creating_anything(tmp_path, capsys):
    cfg = config(tmp_path)
    path = tmp_path/'pipeline.yaml'
    path.write_text(yaml.safe_dump(cfg))
    assert pipeline.main(['verify', '--config', str(path), '--only', 'weighting']) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'not_started' and len(report['checks']) == 5
    assert not Path(cfg['output_root']).exists()
