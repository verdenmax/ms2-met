"""Failure and recovery contracts for real extraction orchestration."""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pandas as pd
import pytest

from tools import extract_fragment_structure as extraction
from tools import silac_improvements as pipeline
from tools.extraction_dependencies import extraction_dependencies, psm_manifest_dependencies
from spectrum.psm_dataset_manifest import write_manifest
from workflows.pair_flow import PairFlow


def recipe(tmp_path, *, library=False):
    psms = tmp_path/'psms.json'
    psms.write_text('[]')
    raw = tmp_path/'run.pfb'
    raw.write_bytes(b'raw')
    path = tmp_path/'source.ini'
    text = f'[input]\nlight_result_file={psms}\nraw_path_1={raw}\n[general]\nfeature_type=0\n'
    if library:
        directory = tmp_path/'library'
        directory.mkdir()
        for name in ('pepdata.pdb', 'pepdata.rt.predb', 'pepdata.ms2.predb'):
            (directory/name).write_bytes(b'library')
        fasta, modifications = tmp_path/'proteins.fasta', tmp_path/'mod.ini'
        fasta.write_text('>protein\nPEPTIDE\n')
        modifications.write_text('modifications')
        text += f'[speclib]\nspeclib_dir={directory}\nspeclib_fasta={fasta}\nspeclib_mod={modifications}\n'
    path.write_text(text)
    return path


def accounting(**changes):
    return {'n_scheduled': 2, 'n_accounted': 2,
            'n_successful_before_postfilter': 2, 'n_failed_or_unreturned': 0,
            'n_skipped_unknown_raw': 0, 'n_filtered_heavy_out_of_range': 1,
            'n_output': 1, 'pool_broken': False, **changes}


def publish(output):
    frame = pd.DataFrame({'fragment_structure_valid': [1], 'fragment_structure_status': ['ok']})
    PairFlow._publish_results(frame, output/'features.csv', accounting())


def test_wrapper_rejects_zero_exit_with_explicit_partial_marker(tmp_path, monkeypatch):
    source = recipe(tmp_path)
    output = tmp_path/'extraction'
    def execute(*args, **kwargs):
        publish(output)
        (output/'features.csv.PARTIAL_INCOMPLETE').write_text('pool failure')
    monkeypatch.setattr(extraction.subprocess, 'run', execute)
    with pytest.raises(ValueError, match='incomplete feature extraction'):
        extraction.main(['--config', str(source), '--output-dir', str(output)])
    audit = json.loads((output/'structure_extraction.json').read_text())
    assert audit['status'] == 'failed'
    # Even an old, incorrectly completed audit cannot bypass the marker.
    audit['status'] = 'complete'
    (output/'structure_extraction.json').write_text(json.dumps(audit))
    with pytest.raises(ValueError, match='incomplete feature extraction'):
        extraction.main(['--config', str(source), '--output-dir', str(output), '--resume'])


@pytest.mark.parametrize('status', ['prepared', 'running', 'failed'])
def test_owned_incomplete_csv_is_preserved_retried_then_reused(tmp_path, monkeypatch, status):
    source = recipe(tmp_path)
    output = tmp_path/'extraction'
    extraction.prepare_run(source, output)
    partial = b'partial diagnostic rows\n'
    (output/'features.csv').write_bytes(partial)
    (output/'features.csv.PARTIAL_INCOMPLETE').write_text('interruption')
    audit_file = output/'structure_extraction.json'
    audit = json.loads(audit_file.read_text())
    audit.update(status=status, input_code_sha256=extraction._extraction_fingerprints(source))
    audit_file.write_text(json.dumps(audit))
    calls = []
    def execute(*args, **kwargs):
        calls.append(args)
        assert not (output/'features.csv').exists()
        publish(output)
    monkeypatch.setattr(extraction.subprocess, 'run', execute)
    args = ['--config', str(source), '--output-dir', str(output), '--resume']
    extraction.main(args)
    extraction.main(args)
    assert len(calls) == 1
    archive = list((tmp_path/'.extraction.incomplete-attempts').iterdir())
    assert len(archive) == 1
    assert (archive[0]/'features.csv').read_bytes() == partial
    assert (archive[0]/'features.csv.PARTIAL_INCOMPLETE').exists()
    complete = extraction.verify_completed_run(source, output)
    assert complete['extraction_accounting']['n_filtered_heavy_out_of_range'] == 1


def test_resume_refuses_unowned_outputs_and_changed_owned_inputs(tmp_path):
    source = recipe(tmp_path)
    output = tmp_path/'unknown'
    output.mkdir()
    (output/'features.csv').write_text('user data')
    with pytest.raises(ValueError, match='unowned'):
        extraction.resume_run(source, output)
    assert (output/'features.csv').read_text() == 'user data'
    owned = tmp_path/'owned'
    extraction.prepare_run(source, owned)
    audit_file = owned/'structure_extraction.json'
    audit = json.loads(audit_file.read_text())
    audit.update(status='failed', input_code_sha256=extraction._extraction_fingerprints(source))
    audit_file.write_text(json.dumps(audit))
    (tmp_path/'psms.json').write_text('[1]')
    with pytest.raises(ValueError, match='inputs changed'):
        extraction.resume_run(source, owned)
    assert owned.exists() and not (tmp_path/'.owned.incomplete-attempts').exists()


def test_completed_tampered_output_is_never_quarantined_or_overwritten(tmp_path, monkeypatch):
    source = recipe(tmp_path)
    output = tmp_path/'extraction'
    monkeypatch.setattr(extraction.subprocess, 'run', lambda *args, **kwargs: publish(output))
    args = ['--config', str(source), '--output-dir', str(output), '--resume']
    extraction.main(args)
    (output/'features.csv').write_text('tampered')
    with pytest.raises(ValueError, match='frozen inputs'):
        extraction.main(args)
    assert (output/'features.csv').read_text() == 'tampered'
    assert not (tmp_path/'.extraction.incomplete-attempts').exists()


def test_resume_cannot_move_an_active_attempt_or_follow_output_symlink(tmp_path):
    source = recipe(tmp_path)
    output = tmp_path/'extraction'
    extraction.prepare_run(source, output)
    with (tmp_path/'.extraction.extraction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            extraction.main(['--config', str(source), '--output-dir', str(output), '--resume'])
    assert output.exists() and not (tmp_path/'.extraction.incomplete-attempts').exists()
    alias = tmp_path/'alias'
    alias.symlink_to(output, target_is_directory=True)
    with pytest.raises(ValueError, match='symbolic link'):
        extraction.main(['--config', str(source), '--output-dir', str(alias), '--resume'])


def test_pipeline_and_wrapper_recover_owned_partial_stage_preserving_upstream(tmp_path, monkeypatch):
    source = recipe(tmp_path, library=True)
    cfg = pipeline.load_config(pipeline.PROJECT/'config/silac_improvements.yaml')
    cfg['output_root'] = str(tmp_path/'pipeline')
    cfg['inputs']['q01_extraction_config'] = str(source)
    extraction_stage = pipeline.select_stages(pipeline.stages(cfg), ['extract-q01'])[0]
    output = Path(cfg['output_root'])/'extract-q01'
    upstream_output = Path(cfg['output_root'])/'upstream.csv'
    upstream = {'name': 'fixture', 'required': [str(tmp_path/'psms.json')],
                'dependencies': [], 'outputs': [str(upstream_output)], 'command': ['upstream']}
    calls = {'upstream': 0, 'producer': 0}
    def execute(command, **kwargs):
        if command == ['upstream']:
            calls['upstream'] += 1
            upstream_output.write_text('unchanged completed upstream')
        elif '-m' in command:
            extraction.main(command[3:])
        else:
            calls['producer'] += 1
            publish(output)
            if calls['producer'] == 1:
                raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(pipeline.subprocess, 'run', execute)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run(cfg, [upstream, extraction_stage])
    state = pipeline.run(cfg, [upstream, extraction_stage])
    pipeline.run(cfg, [upstream, extraction_stage])
    assert calls == {'upstream': 1, 'producer': 2}
    assert state['stages']['extract-q01']['status'] == 'complete'
    assert list((Path(cfg['output_root'])/'.extract-q01.incomplete-attempts').iterdir())
    (tmp_path/'library/pepdata.ms2.predb').write_bytes(b'changed')
    with pytest.raises(ValueError, match='inputs changed'):
        pipeline.run(cfg, [upstream, extraction_stage])
    assert calls == {'upstream': 1, 'producer': 2}


@pytest.mark.parametrize('changes', [
    {'n_failed_or_unreturned': 1, 'n_successful_before_postfilter': 1,
     'n_filtered_heavy_out_of_range': 0},
    {'n_skipped_unknown_raw': 1},
    {'pool_broken': True},
])
def test_producer_writes_diagnostic_partial_results_but_raises_on_loss(tmp_path, changes):
    result = tmp_path/'features.csv'
    with pytest.raises(RuntimeError, match='incomplete feature extraction'):
        PairFlow._publish_results(pd.DataFrame({'a': [1]}), result, accounting(**changes))
    audit = json.loads((tmp_path/'features.csv.extraction_audit.json').read_text())
    assert audit['status'] == 'incomplete'
    assert result.exists() and (tmp_path/'features.csv.PARTIAL_INCOMPLETE').exists()


def test_pool_break_accounts_for_every_scheduled_row_and_short_batches_fail():
    broken, other = Future(), Future()
    broken.set_exception(BrokenProcessPool('worker died'))
    other.set_result(([{'a': 1}], 0))
    rows, errors, attempted, failed = PairFlow._collect_batch_results({broken: 5, other: 1})
    assert failed and attempted == 6 and errors == 6 - len(rows)
    short = Future()
    short.set_result(([{'a': 1}], 0))
    assert PairFlow._collect_batch_results({short: 4}) == ([{'a': 1}], 3, 4, False)


def test_marker_exists_before_any_csv_publication(tmp_path, monkeypatch):
    result = tmp_path/'features.csv'
    def interrupted_write(*args, **kwargs):
        assert (tmp_path/'features.csv.PARTIAL_INCOMPLETE').exists()
        raise KeyboardInterrupt
    monkeypatch.setattr(pd.DataFrame, 'to_csv', interrupted_write)
    with pytest.raises(KeyboardInterrupt):
        PairFlow._publish_results(pd.DataFrame({'a': [1]}), result, accounting())
    assert not result.exists() and (tmp_path/'features.csv.PARTIAL_INCOMPLETE').exists()


def extraction_stage(source):
    return {'name': 'extract-q01', 'required': [str(source)]}


def test_speclib_missing_paths_and_required_members_fail_preflight(tmp_path):
    source = recipe(tmp_path, library=True)
    cfg = {'generation': {'enabled': False}}
    stage = extraction_stage(source)
    missing = tmp_path/'library/pepdata.ms2.predb'
    missing.unlink()
    check = pipeline.preflight(cfg, [stage])['checks'][0]
    assert check['status'] == 'missing_inputs'
    missing.write_bytes(b'restored')
    assert pipeline.preflight(cfg, [stage])['checks'][0]['status'] == 'ready_after_dependencies'
    (tmp_path/'mod.ini').unlink()
    check = pipeline.preflight(cfg, [stage])['checks'][0]
    assert str(tmp_path/'mod.ini') in check['missing']


@pytest.mark.parametrize('filename', ['library/pepdata.ms2.predb', 'library/extra.parquet',
                                      'proteins.fasta', 'mod.ini'])
def test_library_inputs_and_directory_membership_invalidate_both_fingerprints(tmp_path, filename):
    source = recipe(tmp_path, library=True)
    cfg = {'generation': {'enabled': False}}
    stage = extraction_stage(source)
    def snapshot():
        return {str(path): pipeline._input_fingerprint(path)
                for path in pipeline.stage_inputs(stage, cfg)}
    previous, extraction_previous = snapshot(), extraction._extraction_fingerprints(source)
    (tmp_path/filename).write_bytes(b'changed library input')
    assert snapshot() != previous
    assert extraction._extraction_fingerprints(source) != extraction_previous


def test_disabled_speclib_does_not_require_unused_paths(tmp_path):
    source = recipe(tmp_path)
    source.write_text(source.read_text()+'[speclib]\nspeclib_dir=\nspeclib_fasta=/missing\n')
    check = pipeline.preflight({'generation': {'enabled': False}}, [extraction_stage(source)])['checks'][0]
    assert check['status'] == 'ready_after_dependencies'


@pytest.mark.parametrize('change', ['added', 'edited', 'removed'])
def test_psm_sidecar_changes_invalidate_pipeline_and_extraction_resume(tmp_path, monkeypatch, change):
    source = recipe(tmp_path)
    source.write_text(source.read_text().replace('[input]', '[input]\nsearch_engine_type=0'))
    sidecar = Path(str(tmp_path/'psms.json')+'.manifest.json')
    if change != 'added':
        write_manifest(str(tmp_path/'psms.json'), [], 'silac')
    cfg = pipeline.load_config(pipeline.PROJECT/'config/silac_improvements.yaml')
    cfg['output_root'] = str(tmp_path/'pipeline')
    cfg['inputs']['q01_extraction_config'] = str(source)
    plan = pipeline.select_stages(pipeline.stages(cfg), ['extract-q01'])
    output = Path(cfg['output_root'])/'extract-q01'
    calls = []
    def execute(command, **kwargs):
        if '-m' in command:
            extraction.main(command[3:])
        else:
            calls.append(command)
            publish(output)
    monkeypatch.setattr(pipeline.subprocess, 'run', execute)
    pipeline.run(cfg, plan)
    pipeline.run(cfg, plan)
    extraction.verify_completed_run(source, output)
    if change == 'removed':
        sidecar.unlink()
    elif change == 'added':
        write_manifest(str(tmp_path/'psms.json'), [], 'silac')
    else:
        manifest = json.loads(sidecar.read_text())
        manifest['labeling'] = 'n15'
        sidecar.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='stage inputs changed'):
        pipeline.run(cfg, plan)
    with pytest.raises(ValueError, match='frozen inputs'):
        extraction.verify_completed_run(source, output)
    assert len(calls) == 1


@pytest.mark.parametrize('labeling', ['c13', '13C', 'n15', '15N'])
def test_uniform_label_psm_manifest_is_required_in_preflight(tmp_path, labeling):
    source = recipe(tmp_path)
    source.write_text(source.read_text().replace('[input]', '[input]\nsearch_engine_type=0')
                      + f'labeling={labeling}\n')
    sidecar = Path(str(tmp_path/'psms.json')+'.manifest.json')
    stage, cfg = extraction_stage(source), {'generation': {'enabled': False}}
    check = pipeline.preflight(cfg, [stage])['checks'][0]
    assert str(sidecar) in check['missing']
    with pytest.raises(FileNotFoundError):
        extraction._extraction_fingerprints(source)
    write_manifest(str(tmp_path/'psms.json'), [], labeling)
    assert pipeline.preflight(cfg, [stage])['checks'][0]['status'] == 'ready_after_dependencies'
    assert sidecar in extraction_dependencies(source)


def test_unused_psm_sidecars_do_not_become_dependencies(tmp_path):
    source = recipe(tmp_path)
    sidecar = tmp_path/'psms.json.manifest.json'
    sidecar.write_text('not consumed by a non-custom search engine')
    assert sidecar not in extraction_dependencies(source)
    source.write_text(source.read_text().replace('[input]', '[input]\nsearch_engine_type=0')
                      + 'labeling=n15\n')
    sidecar.unlink()
    # A generated candidate PSM and its sidecar do not exist at preflight time.
    assert sidecar not in extraction_dependencies(source, include_search_results=False)


def test_manifest_dependency_uses_dataset_alias_sidecar_and_rejects_dangling_link(tmp_path):
    dataset, alias = tmp_path/'actual.json', tmp_path/'alias.json'
    dataset.write_text('[]')
    alias.symlink_to(dataset)
    actual_sidecar, alias_sidecar = Path(str(dataset)+'.manifest.json'), Path(str(alias)+'.manifest.json')
    actual_sidecar.write_text('unused target sidecar')
    assert psm_manifest_dependencies(alias) == {}
    alias_sidecar.write_text('consumed alias sidecar')
    assert psm_manifest_dependencies(alias) == {alias_sidecar: 'file'}
    alias_sidecar.unlink()
    missing_target = tmp_path/'missing-manifest.json'
    alias_sidecar.symlink_to(missing_target)
    assert psm_manifest_dependencies(alias) == {missing_target: 'file'}
    with pytest.raises(FileNotFoundError):
        pipeline.check_dependency(missing_target, 'file')


def test_producer_retains_resume_lock_after_wrapper_sigkill(tmp_path):
    """An orphan producer must finish before its output directory can move."""
    source = recipe(tmp_path)
    output = tmp_path/'extraction'
    ready = tmp_path/'producer-ready.json'
    release = tmp_path/'release-producer'
    producer_code = f'''
import json, os, time
from pathlib import Path
ready = Path({str(ready)!r})
temporary = ready.with_suffix('.tmp')
temporary.write_text(json.dumps({{'pid': os.getpid()}}))
os.replace(temporary, ready)
deadline = time.monotonic() + 15
while not Path({str(release)!r}).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('test did not release producer')
    time.sleep(.02)
Path({str(output/'features.csv')!r}).write_text('orphan producer diagnostics')
'''
    wrapper = tmp_path/'wrapper.py'
    wrapper.write_text(f'''
import subprocess, sys
from tools import extract_fragment_structure as extraction
original_run = subprocess.run
def run_stub_producer(*args, **kwargs):
    return original_run([sys.executable, '-c', {producer_code!r}],
                        check=True, pass_fds=kwargs.get('pass_fds', ()))
extraction.subprocess.run = run_stub_producer
extraction.main(['--config', {str(source)!r}, '--output-dir', {str(output)!r}])
''')
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (
        str(extraction.PROJECT), os.environ.get('PYTHONPATH', ''))))}
    producer_pid = None
    with (tmp_path/'wrapper.log').open('w') as log:
        process = subprocess.Popen([sys.executable, str(wrapper)], cwd=extraction.PROJECT,
                                   env=environment, stdout=log, stderr=log,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists():
                assert process.poll() is None, (tmp_path/'wrapper.log').read_text()
                assert time.monotonic() < deadline, 'producer readiness timed out'
                time.sleep(.02)
            producer_pid = json.loads(ready.read_text())['pid']
            process.kill()
            process.wait(timeout=5)
            os.kill(producer_pid, 0)
            args = ['--config', str(source), '--output-dir', str(output),
                    '--resume', '--prepare-only']
            with pytest.raises(BlockingIOError):
                extraction.main(args)
            archive = tmp_path/'.extraction.incomplete-attempts'
            assert output.exists() and not archive.exists()

            release.touch()
            deadline = time.monotonic() + 5
            while True:
                try:
                    extraction.main(args)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline, 'producer did not release lock'
                    time.sleep(.02)
            attempts = list(archive.iterdir())
            assert len(attempts) == 1
            assert (attempts[0]/'features.csv').read_text() == 'orphan producer diagnostics'
            assert not (output/'features.csv').exists()
        finally:
            # Also clean up a producer that failed before publishing its PID.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.poll() is None:
                process.wait(timeout=5)
