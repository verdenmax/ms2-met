"""Pipeline planning is read-only; interrupted and completed stages differ."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import yaml

from tools import silac_improvements as pipeline


def config(tmp_path):
    cfg = pipeline.load_config(pipeline.PROJECT/'config/silac_improvements.yaml')
    cfg['output_root'] = str(tmp_path/'output')
    return cfg


def parent_plan(tmp_path):
    cfg = config(tmp_path)
    cfg['generation']['enabled'] = True
    psms, splits = tmp_path/'psms.json', tmp_path/'splits.tsv'
    psms.write_text('[]')
    splits.write_text('raw\tsplit\n')
    source = tmp_path/'parents.ini'
    recipe = pipeline._ini(pipeline._path(cfg['generation']['parent_config']))
    recipe['counterfactual_parents']['input_psms'] = str(psms)
    recipe['counterfactual_parents']['raw_split_table'] = str(splits)
    with source.open('w') as handle:
        recipe.write(handle)
    cfg['generation']['parent_config'] = str(source)
    return cfg, pipeline.select_stages(pipeline.stages(cfg), ['parents'])


def test_plan_is_read_only_and_selects_dependencies(tmp_path):
    cfg = config(tmp_path)
    plan = pipeline.select_stages(pipeline.stages(cfg), ['weighting'])
    assert [s['name'] for s in plan] == ['extract-q01', 'extract-neg20', 'structure', 'neg20', 'weighting']
    assert not Path(cfg['output_root']).exists()
    cfg['generation']['enabled'] = True
    plan = pipeline.select_stages(pipeline.stages(cfg), ['augmentation'])
    names = [s['name'] for s in plan]
    assert names.index('parents') < names.index('negatives') < names.index('extract-candidates') < names.index('mining')
    assert 'reliability' not in names and 'weighting' not in names
    with pytest.raises(ValueError, match='unknown'):
        pipeline.select_stages(plan, ['unrecognised'])


def test_preflight_reports_nested_missing_raw_and_preserves_files(tmp_path):
    cfg = config(tmp_path)
    ini = tmp_path/'extraction.ini'
    ini.write_text('[input]\nraw_num = 1\nraw_path_1 = /missing/raw.pfb\nlight_result_file = /missing/psms.json\n[general]\nfeature_type = 0\n')
    cfg['inputs']['q01_extraction_config'] = str(ini)
    before = ini.read_bytes()
    report = pipeline.preflight(cfg, pipeline.select_stages(pipeline.stages(cfg), ['extract-q01']))
    assert not report['ready']
    assert set(report['checks'][0]['missing']) == {'/missing/raw.pfb', '/missing/psms.json'}
    assert ini.read_bytes() == before and not Path(cfg['output_root']).exists()


@pytest.mark.parametrize('suffix', ['.ini', '.INI', '.cfg', ''])
def test_extraction_dependency_checks_do_not_depend_on_recipe_suffix(tmp_path, suffix):
    cfg = config(tmp_path)
    ini = tmp_path/f'extraction{suffix}'
    psms = tmp_path/'psms.json'
    psms.write_text('[]')
    library = tmp_path/'library'
    library.mkdir()
    for name in ('pepdata.pdb', 'pepdata.rt.predb', 'pepdata.ms2.predb'):
        (library/name).write_bytes(b'library')
    fasta, mod = tmp_path/'proteins.fasta', tmp_path/'mod.ini'
    fasta.write_text('>protein\nPEPTIDE\n')
    mod.write_text('modifications')
    ini.write_text(f'[input]\nlight_result_file={psms}\n[general]\nfeature_type=0\n'
                   f'[speclib]\nspeclib_dir={library}\nspeclib_fasta={fasta}\nspeclib_mod={mod}\n')
    cfg['inputs']['q01_extraction_config'] = str(ini)
    plan = pipeline.select_stages(pipeline.stages(cfg), ['extract-q01'])
    def fingerprints():
        return {str(path): pipeline._input_fingerprint(path)
                for path in pipeline.stage_inputs(plan[0], cfg)}
    before = fingerprints()
    missing = library/'pepdata.ms2.predb'
    missing.unlink()
    report = pipeline.preflight(cfg, plan)
    assert not report['ready'] and report['checks'][0]['status'] == 'missing_inputs'
    missing.write_bytes(b'changed')
    assert pipeline.preflight(cfg, plan)['checks'][0]['status'] == 'ready_after_dependencies'
    assert fingerprints() != before


def test_resume_retries_failure_reuses_completed_and_rejects_drift(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    source = tmp_path/'input.csv'
    source.write_text('label\n1\n')
    output = Path(cfg['output_root'])/'result.csv'
    stage = {'name': 'fixture', 'required': [str(source)], 'dependencies': [],
             'outputs': [str(output)], 'command': ['fixture-command']}
    monkeypatch.setattr(pipeline, 'preflight', lambda *args: {'ready': True})
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, command)
        output.write_text('complete\n')
    monkeypatch.setattr(pipeline.subprocess, 'run', execute)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run(cfg, [stage])
    state = pipeline.run(cfg, [stage])
    assert state['stages']['fixture']['status'] == 'complete'
    pipeline.run(cfg, [stage])
    assert len(calls) == 2
    output.write_text('tampered\n')
    with pytest.raises(ValueError, match='artifacts changed'):
        pipeline.run(cfg, [stage])
    output.write_text('complete\n')
    source.write_text('label\n0\n')
    with pytest.raises(ValueError, match='inputs changed'):
        pipeline.run(cfg, [stage])
    altered = copy.deepcopy(cfg)
    altered['synthetic_weight'] = .5
    with pytest.raises(ValueError, match='config/code changed'):
        pipeline.run(altered, [stage])
    monkeypatch.setattr(pipeline, '_runtime_versions', lambda: {'python': 'changed'})
    with pytest.raises(ValueError, match='runtime differs'):
        pipeline.run(cfg, [stage])


def test_generation_recipes_are_isolated_and_do_not_touch_originals(tmp_path):
    cfg = config(tmp_path)
    cfg['generation']['enabled'] = True
    originals = {key: pipeline._path(cfg['generation'][key]).read_bytes()
                 for key in ('parent_config', 'negative_config')}
    pipeline._materialize_generation(cfg, {'parents', 'negatives'})
    folder = Path(cfg['output_root'])/'generated'
    parents = pipeline._ini(folder/'parents.ini')['counterfactual_parents']
    negatives = pipeline._ini(folder/'negatives.ini')['counterfactual']
    assert Path(parents['output_psms']) == folder/'parents.json'
    assert negatives['parents'] == parents['output_psms']
    assert Path(negatives['output_manifest']) == folder/'candidates.tsv'
    for key, contents in originals.items():
        assert pipeline._path(cfg['generation'][key]).read_bytes() == contents


def test_unknown_config_keys_fail_closed(tmp_path):
    cfg = config(tmp_path)
    cfg['synthethic_weight'] = .1
    path = tmp_path/'bad.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='keys/schema'):
        pipeline.load_config(path)


@pytest.mark.parametrize('change', ['added', 'edited', 'removed'])
def test_parent_input_manifest_changes_prevent_resume(tmp_path, monkeypatch, change):
    cfg, plan = parent_plan(tmp_path)
    sidecar = tmp_path/'psms.json.manifest.json'
    if change != 'added':
        sidecar.write_text('{"labeling":"silac"}')
    calls = []
    def generate(*args, **kwargs):
        calls.append(args)
        for output in plan[0]['outputs']:
            Path(output).write_text('complete')
    monkeypatch.setattr(pipeline.subprocess, 'run', generate)
    pipeline.run(cfg, plan)
    pipeline.run(cfg, plan)
    if change == 'removed':
        sidecar.unlink()
    else:
        sidecar.write_text('{"labeling":"n15"}')
    with pytest.raises(ValueError, match='stage inputs changed: parents'):
        pipeline.run(cfg, plan)
    assert len(calls) == 1


@pytest.mark.parametrize('stage_name,filename', [('parents', 'parents'), ('negatives', 'candidates')])
def test_generated_psm_manifest_is_required_and_hashed(tmp_path, stage_name, filename):
    cfg, _ = parent_plan(tmp_path)
    stage = next(s for s in pipeline.stages(cfg) if s['name'] == stage_name)
    sidecar = Path(cfg['output_root'])/'generated'/f'{filename}.json.manifest.json'
    assert str(sidecar) in stage['outputs']
    for output in stage['outputs']:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path != sidecar:
            path.write_text('complete')
    with pytest.raises(FileNotFoundError, match='no expected output'):
        pipeline._outputs(stage)
    sidecar.write_text('{"labeling":"silac"}')
    before = pipeline._outputs(stage)
    sidecar.write_text('{"labeling":"n15"}')
    assert before != pipeline._outputs(stage)


def test_generator_retains_pipeline_lock_after_wrapper_sigkill(tmp_path, monkeypatch):
    cfg, plan = parent_plan(tmp_path)
    root = Path(cfg['output_root'])
    ready, release = tmp_path/'ready.json', tmp_path/'release'
    producer_code = f'''
import json, os, time
from pathlib import Path
outputs = {plan[0]['outputs']!r}
for output in outputs:
    Path(output).write_text('orphan partial output')
ready = Path({str(ready)!r})
temporary = ready.with_suffix('.tmp')
temporary.write_text(json.dumps({{'pid': os.getpid()}}))
os.replace(temporary, ready)
deadline = time.monotonic() + 20
while not Path({str(release)!r}).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('test did not release generator')
    time.sleep(.02)
for output in outputs:
    Path(output).write_text('orphan final output')
'''
    plan[0]['command'] = [sys.executable, '-c', producer_code]
    wrapper = tmp_path/'wrapper.py'
    wrapper.write_text(f'from tools import silac_improvements as pipeline\npipeline.run({cfg!r}, {plan!r})\n')
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (
        str(pipeline.PROJECT), os.environ.get('PYTHONPATH', ''))))}
    with (tmp_path/'wrapper.log').open('w') as log:
        process = subprocess.Popen([sys.executable, str(wrapper)], cwd=pipeline.PROJECT,
                                   env=environment, stdout=log, stderr=log,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 15
            while not ready.exists():
                assert process.poll() is None, (tmp_path/'wrapper.log').read_text()
                assert time.monotonic() < deadline, 'generator readiness timed out'
                time.sleep(.02)
            process.kill()
            process.wait(timeout=5)
            os.kill(json.loads(ready.read_text())['pid'], 0)
            state_before = (root/'pipeline_state.json').read_bytes()
            generated_recipe = root/'generated/parents.ini'
            recipe_before = generated_recipe.stat().st_mtime_ns
            with pytest.raises(BlockingIOError):
                pipeline.run(cfg, plan)
            assert (root/'pipeline_state.json').read_bytes() == state_before
            assert generated_recipe.stat().st_mtime_ns == recipe_before
            assert all(Path(p).read_text() == 'orphan partial output' for p in plan[0]['outputs'])

            calls = []
            def retry(*args, **kwargs):
                calls.append(args)
                assert all(not Path(p).exists() for p in plan[0]['outputs'])
                for output in plan[0]['outputs']:
                    Path(output).write_text('retried complete output')
            monkeypatch.setattr(pipeline.subprocess, 'run', retry)
            release.touch()
            deadline = time.monotonic() + 10
            while True:
                try:
                    state = pipeline.run(cfg, plan)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline, 'generator did not release lock'
                    time.sleep(.02)
            assert state['stages']['parents']['status'] == 'complete'
            assert state['stages']['parents']['outputs'] == pipeline._outputs(plan[0])
            pipeline.run(cfg, plan)
            assert len(calls) == 1
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.poll() is None:
                process.wait(timeout=5)
