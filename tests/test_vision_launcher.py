from pathlib import Path
import importlib.util,json
import pytest

spec=importlib.util.spec_from_file_location('vision_launcher',Path(__file__).resolve().parents[1]/'board/start_vision.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)

def test_owner_rejects_time_fault_before_connecting(tmp_path,monkeypatch):
    p=tmp_path/'evidence/run/control/consumer/status.json';p.parent.mkdir(parents=True)
    state={'pid':123,'actuation':True,'phase':'needs_attention_holding','error':'Consumer: Reference deadline invalid',
           'config_sha256':'same','capabilities':['producer_reconnect']}
    p.write_text(json.dumps(state));monkeypatch.setattr(launcher,'process_alive',lambda pid:True)
    with pytest.raises(RuntimeError,match='non-resumable fault'):launcher.controller_owner(tmp_path,'same')
    state['error']='ball_track_stale';p.write_text(json.dumps(state))
    assert launcher.controller_owner(tmp_path,'same')==p.parent.parent
    with pytest.raises(RuntimeError,match='busy'):launcher.controller_owner(tmp_path,'different')

def test_owner_does_not_start_over_multiple_or_stopped_controllers(tmp_path,monkeypatch):
    monkeypatch.setattr(launcher,'process_alive',lambda pid:True)
    for name in ['a','b']:
        p=tmp_path/f'evidence/{name}/control/consumer/status.json';p.parent.mkdir(parents=True)
        p.write_text(json.dumps({'pid':123,'phase':'needs_attention_holding'}))
    with pytest.raises(RuntimeError,match='Multiple'):launcher.controller_owner(tmp_path,'same')
