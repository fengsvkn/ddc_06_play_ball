import copy
import numpy as np
from kendama.dropout import DropoutBridge
from kendama.kalman import BallKalman
from kendama.contracts import Encoders,packet_from_service
from kendama.tracking import KeypointTracker
from kendama.kinematics import make_kinematics
from test_optimized_image import report


CONFIG={'enabled':True,'max_prediction_age_s':.6,'max_position_sigma_m':.2,
        'recovery_blend_s':.12,'reacquire_distance_m':.12}


def test_hanging_dropout_is_bounded_not_a_measurement():
    k=BallKalman();bridge=DropoutBridge(CONFIG,.25);anchor=np.array([.3,0,.7])
    for t in np.arange(0,.5,.02):
        assert k.update(anchor+[0,0,-.28],t,np.eye(3)*1e-5)[0]
        bridge.remember(k,anchor)
    seen=k.last_seen;accepted=k.accepted
    for dt in [.1,.25,.5]:
        state=bridge.state(seen+dt,anchor,np.zeros(3))
        assert state['valid'] and state['estimate_source']=='dynamics_prediction'
        np.testing.assert_allclose(state['position'],anchor+[0,0,-.28],atol=1e-6)
        assert state['age_s']>=dt-1e-8
    assert bridge.state(seen+.61,anchor,np.zeros(3)) is None
    assert k.last_seen==seen and k.accepted==accepted


def test_slack_ballistic_and_moving_encoder_anchor():
    k=BallKalman();bridge=DropoutBridge(CONFIG,.25)
    for t in np.arange(0,.2,.01):
        p=np.array([.3,0,.6])+[.2*t,0,1.5*t-4.905*t*t]
        k.update(p,t,np.eye(3)*1e-6);bridge.remember(k,[.3,0,.6])
    s=bridge.state(k.last_seen+.10,[.32,0,.6],[.2,0,0])
    expected=k.x[:3]+k.x[3:6]*.10+[0,0,-4.905*.10**2]
    assert np.linalg.norm(s['position']-expected)<.01
    assert np.linalg.norm(s['position']+[0,0,.03]-[.32,0,.6])<=.25+1e-8


def test_real_reacquisition_keeps_identity_continuity_and_rejects_far_ball(project):
    p=copy.copy(project);p.runtime=copy.deepcopy(project.runtime);p.runtime['dropout_prediction']=CONFIG
    kin=make_kinematics(p);tr=KeypointTracker(p,kin)
    q=np.asarray(p.control['home_rad']);dq=np.zeros(6)
    a,_,_=kin.anchor(q,dq,p.control['anchor_offset_cup_m']);uv=tr.geometry.project(a+[0,0,-.28])
    for t in np.arange(10,10.5,.02):
        assert tr.observe(packet_from_service(report(t,uv),'tracked_image'),Encoders(t,q,dq))
    seen=tr.filter.last_seen;count=tr.filter.accepted
    state=tr.state(10.8,Encoders(10.8,q,dq));assert state['valid']
    far=tr.geometry.project(a+[.2,0,-.12])
    assert not tr.observe(packet_from_service(report(10.8,far,track_id=9),'tracked_image'),Encoders(10.8,q,dq))
    assert tr.filter.last_seen==seen and tr.service_track_id==7
    before=tr.state(10.82,Encoders(10.82,q,dq))
    assert tr.observe(packet_from_service(report(10.82,uv+[3,0],track_id=9),'tracked_image'),Encoders(10.82,q,dq))
    assert tr.service_track_id==9 and tr.filter.accepted==count+1
    assert tr.state(10.82,Encoders(10.82,q,dq))['valid']
    assert tr.diagnostic['service_track_reassociated']
    assert np.linalg.norm(tr.state(10.82,Encoders(10.82,q,dq))['position']-before['position'])<1e-5
    assert tr.state(11.5,Encoders(11.5,q,dq)) is None


def test_recovery_blend_position_and_velocity_at_both_ends():
    k=BallKalman();b=DropoutBridge(CONFIG,.25)
    for t in np.arange(0,.3,.02):
        k.update([0,0,-.28],t,np.eye(3)*1e-5);b.remember(k,[0,0,0])
    old=b.state(.5,[0,0,0],[0,0,0]);b.resume_filter(k,old,.5)
    assert k.update([.025,0,-.278],.5,np.eye(3)*1e-5)[0]
    b.remember(k,[0,0,0],old)
    s=b.state(.5,[0,0,0],[0,0,0])
    np.testing.assert_allclose(s['position'],old['position'],atol=1e-10)
    np.testing.assert_allclose(s['velocity'],old['velocity'],atol=1e-10)
    for t in [.61999,.62,.62001]:assert np.isfinite(b.state(t,[0,0,0],[0,0,0])['velocity']).all()
