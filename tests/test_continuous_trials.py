from pathlib import Path
import importlib.util
import numpy as np
import pytest
from kendama.batch_robot import initial_ball_settled,measured_ball_settled

spec=importlib.util.spec_from_file_location('sdk_bridge_batch',Path(__file__).resolve().parents[1]/'board/sdk_bridge.py')
bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)

def test_resume_only_after_visual_stop_and_same_pose():
    q=bridge.CommandQueue([[-2,2]]*6)
    q.offer({'sequence':7,'references':[{'deadline':10.01,'q_rad':[0]*6,'dq_rad_s':[0]*6}]},10)
    bridge.resume_from_hold(q,{'held_q_rad':[0]*6},np.zeros(6),'needs_attention_holding','ball_track_stale')
    assert not q.items and q.sequence==7
    q.offer({'sequence':8,'references':[{'deadline':10.1,'q_rad':[0]*6,'dq_rad_s':[0]*6}]},10.09)
    assert q.due(10.1) is not None

@pytest.mark.parametrize('phase,reason,expected',[('running','ball_track_stale',0),('needs_attention_holding','Actual motor STATE feedback stale',0),('needs_attention_holding','stop_requested',0),('needs_attention_holding','ball_track_stale',.1)])
def test_resume_cannot_clear_hardware_fault_stop_or_pose_jump(phase,reason,expected):
    q=bridge.CommandQueue([[-2,2]]*6)
    with pytest.raises(ValueError):bridge.resume_from_hold(q,{'held_q_rad':[expected]*6},np.zeros(6),phase,reason)

def test_unmeasured_or_swinging_ball_cannot_start_retry():
    anchor=np.array([.4,0,.8]);state={'valid':True,'position':anchor+[0,0,-.28],'velocity':np.zeros(3)}
    assert initial_ball_settled(state,anchor,.25)
    assert not initial_ball_settled(None,anchor,.25)
    assert not initial_ball_settled(dict(state,valid=False),anchor,.25)
    assert not initial_ball_settled(dict(state,velocity=np.array([1.,0,0])),anchor,.25)
    assert not initial_ball_settled(dict(state,position=anchor),anchor,.25)

def test_can7_startup_return_preserves_calibrated_target():
    assert bridge.can7_startup_target(.00355,.03344)==.03344
    for origin in [.3,float('nan')]:
        with pytest.raises(RuntimeError):bridge.can7_startup_target(origin,.03344)

def test_measured_settling_tolerates_pixel_jitter_but_rejects_real_swing_and_gaps():
    anchor=np.array([.4,0,.8]);center=anchor+[0,0,-.28];ts=np.linspace(9.4,10.,31)
    history=[{'t':float(t),'valid':True,'position_m':(center+[.006*np.sin(i*2),0,0]).tolist()} for i,t in enumerate(ts)]
    assert measured_ball_settled(history,10.,anchor,.25)[0]
    moving=[dict(r,position_m=(center+[.8*(r['t']-9.7),0,0]).tolist()) for r in history]
    assert not measured_ball_settled(moving,10.,anchor,.25)[0]
    assert not measured_ball_settled(history[:10],10.,anchor,.25)[0]
    assert not measured_ball_settled(history,10.3,anchor,.25)[0]
