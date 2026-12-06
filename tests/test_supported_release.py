from pathlib import Path
import hashlib, importlib.util, json
import pytest

spec = importlib.util.spec_from_file_location('held_release', Path(__file__).parents[1] / 'board/release_held_controller.py')
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def owner(tmp_path, monkeypatch, phase='needs_attention_holding'):
    config = tmp_path / 'board_config.json'
    config.write_text('{}')
    path = tmp_path / 'evidence/run/control/consumer/status.json'
    path.parent.mkdir(parents=True)
    state = {'pid': 123, 'phase': phase, 'actuation': True,
             'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'error': 'late'}
    path.write_text(json.dumps(state))
    token = ('100', [b'python', str(tmp_path / 'project/board/sdk_bridge.py').encode(),
                     b'--out', str(path.parent).encode(), b'--actuate'])
    monkeypatch.setattr(release, 'process_identity', lambda pid: token)
    return path, state, token


def test_inspection_never_sends_release(tmp_path, monkeypatch):
    path, state, token = owner(tmp_path, monkeypatch)
    assert release.active_owners(tmp_path) == [(path, state, token)]
    assert not (path.parent / 'release_supported').exists()
    assert not (tmp_path / 'evidence/controller_recovery').exists()


def test_supported_release_waits_for_exit_and_records_old_fault(tmp_path, monkeypatch):
    path, state, token = owner(tmp_path, monkeypatch)
    def finish(unused):
        assert (path.parent / 'release_supported').exists()
        path.write_text(json.dumps(dict(state, phase='stopped')))
        monkeypatch.setattr(release, 'process_identity', lambda pid: None)
    monkeypatch.setattr(release.time, 'sleep', finish)
    result = release.supported_release(tmp_path)
    assert result['phase'] == 'released' and result['previous_status']['error'] == 'late'
    assert not result['motors_enabled_by_tool']
    assert json.loads(Path(result['evidence']).read_text())['phase'] == 'released'


@pytest.mark.parametrize('scenario', ['running', 'multiple', 'config', 'wrong_process', 'changed_process'])
def test_rejects_busy_or_changed_owner_without_release(tmp_path, monkeypatch, scenario):
    path, state, token = owner(tmp_path, monkeypatch)
    if scenario == 'running':
        path.write_text(json.dumps(dict(state, phase='running')))
    elif scenario == 'multiple':
        other = tmp_path / 'evidence/other/control/consumer/status.json'
        other.parent.mkdir(parents=True)
        other.write_text(json.dumps(state))
    elif scenario == 'config':
        (tmp_path / 'board_config.json').write_text('{"changed":true}')
    elif scenario == 'wrong_process':
        monkeypatch.setattr(release, 'process_identity', lambda pid: ('100', [b'unrelated']))
    else:
        tokens = iter([token, None])
        monkeypatch.setattr(release, 'process_identity', lambda pid: next(tokens))
    with pytest.raises(RuntimeError):
        release.supported_release(tmp_path)
    assert not (path.parent / 'release_supported').exists()


def test_exit_timeout_does_not_claim_released(tmp_path, monkeypatch):
    path, state, token = owner(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match='exit is not confirmed'):
        release.supported_release(tmp_path, timeout=0)
    records = list((tmp_path / 'evidence/controller_recovery').glob('*.json'))
    assert json.loads(records[0].read_text())['phase'] == 'release_not_confirmed'
