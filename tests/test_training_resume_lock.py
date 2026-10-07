"""A killed training coordinator cannot leave stale or bypassable locks."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from tools import fragment_structure_validation as training


def protocol():
    return {'schema': training.SCHEMA, 'jobs': [
        {'fold': 0, 'arm': 'b', 'config': 'config.yaml', 'result_dir': 'training/fold_0/b'}]}


@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt])
def test_training_lock_releases_on_exception_and_retries(tmp_path, monkeypatch, failure):
    model_result = tmp_path/'training/fold_0/b/training.cv.json'
    attempts = []
    def execute(*args, **kwargs):
        attempts.append(args)
        assert kwargs['pass_fds']
        if len(attempts) == 1:
            raise failure('interrupted')
        model_result.write_text('complete')
    monkeypatch.setattr(training.subprocess, 'run', execute)
    def validate(*args):
        assert model_result.read_text() == 'complete'
    kwargs = {'verifier': lambda root: (None, protocol()), 'job_validator': validate}
    with pytest.raises(failure):
        training.train_bundle(tmp_path, **kwargs)
    inode = (tmp_path/'.training.lock').stat().st_ino
    training.train_bundle(tmp_path, **kwargs)
    training.train_bundle(tmp_path, **kwargs)
    assert len(attempts) == 2
    assert not (tmp_path/'.train.lock').exists()
    assert (tmp_path/'.training.lock').stat().st_ino == inode


@pytest.mark.parametrize('completed_child', [False, True])
def test_orphan_model_process_blocks_retry_until_exit(tmp_path, monkeypatch, completed_child):
    ready, release = tmp_path/'ready.json', tmp_path/'release'
    root = tmp_path/'bundle'
    root.mkdir()
    directory = root/'training/fold_0/b'
    output = directory/'model.txt'
    marker = directory/'training.cv.json'
    child_code = f'''
import json, os, time
from pathlib import Path
Path({str(output)!r}).write_text('partial')
ready = Path({str(ready)!r})
temporary = ready.with_suffix('.tmp')
temporary.write_text(json.dumps({{'pid': os.getpid()}}))
os.replace(temporary, ready)
deadline = time.monotonic() + 20
while not Path({str(release)!r}).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('test did not release trainer')
    time.sleep(.02)
Path({str(output)!r}).write_text('child finished')
if {completed_child!r}:
    Path({str(marker)!r}).write_text('complete')
'''
    wrapper = tmp_path/'wrapper.py'
    wrapper.write_text(f'''
import subprocess, sys
from pathlib import Path
from tools import fragment_structure_validation as training
original = subprocess.run
def stub(*args, **kwargs):
    return original([sys.executable, '-c', {child_code!r}], check=True,
                    pass_fds=kwargs.get('pass_fds', ()))
training.subprocess.run = stub
training.train_bundle(Path({str(root)!r}),
    verifier=lambda root: (None, {protocol()!r}), job_validator=lambda *args: None)
''')
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (
        str(training.PROJECT), os.environ.get('PYTHONPATH', ''))))}
    with (tmp_path/'wrapper.log').open('w') as log:
        process = subprocess.Popen([sys.executable, str(wrapper)], cwd=training.PROJECT,
                                   env=environment, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 15
            while not ready.exists():
                assert process.poll() is None, (tmp_path/'wrapper.log').read_text()
                assert time.monotonic() < deadline, 'model readiness timed out'
                time.sleep(.02)
            process.kill()
            process.wait(timeout=5)
            os.kill(json.loads(ready.read_text())['pid'], 0)
            calls = []
            def retry(*args, **kwargs):
                calls.append(args)
                assert output.read_text() == 'child finished'
                output.write_text('retried')
                marker.write_text('complete')
            monkeypatch.setattr(training.subprocess, 'run', retry)
            def validate(*args):
                assert marker.read_text() == 'complete'
            kwargs = {'verifier': lambda root: (None, protocol()), 'job_validator': validate}
            with pytest.raises(BlockingIOError):
                training.train_bundle(root, **kwargs)
            assert output.read_text() == 'partial' and not calls
            release.touch()
            deadline = time.monotonic() + 10
            while True:
                try:
                    training.train_bundle(root, **kwargs)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline, 'orphan retained lock after exit'
                    time.sleep(.02)
            training.train_bundle(root, **kwargs)
            assert len(calls) == (0 if completed_child else 1)
            assert json.loads((root/'bundle_status.json').read_text())['status'] == 'trained'
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.poll() is None:
                process.wait(timeout=5)
