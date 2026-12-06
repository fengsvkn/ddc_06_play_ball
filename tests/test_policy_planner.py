import json
import numpy as np
import pytest
from kendama.pipeline import InferencePipeline
from kendama.contracts import Encoders
from kendama.kinematics import Kinematics,make_kinematics
from kendama.planner import ReferencePlanner

def test_onnx_saved_feature_parity(project):
    pipe=InferencePipeline(project);data=np.load(project.root/'validation/historical/policy_io.npz')
    action,phase,aim=pipe.actor.session.run(None,{'features':data['features'].astype(np.float32)})
    np.testing.assert_allclose(action,data['actions'],atol=2e-6,rtol=2e-6)
    assert phase.shape==(len(action),1) and aim.shape==(len(action),3)

def test_jacobian_finite_difference(project):
    kin=Kinematics(project.path(project.runtime['kinematics']));q=np.array(project.control['home_rad'])+[.01,.1,-.1,.02,0,0]
    cup,R,J=kin.forward(q);h=1e-6
    numeric=np.column_stack([(kin.forward(q+np.eye(6)[i]*h)[0]-kin.forward(q-np.eye(6)[i]*h)[0])/(2*h) for i in range(6)])
    np.testing.assert_allclose(J[:3],numeric,atol=1e-8)

def test_planner_velocity_acceleration_jerk_and_packet_offsets(project):
    kin=make_kinematics(project);p=ReferencePlanner(kin,project.control)
    records=[]
    for i in range(120):
        result=p.step([np.sin(i*.08)*.25,0,np.cos(i*.06)*.1]);records.extend(result['references'])
        assert result['can7']=='untouched' and result['actuation'] is False
    times=np.array([r['t_trial_s'] for r in records]);q=np.array([r['q_rad'] for r in records])
    v=np.array([r['dq_rad_s'] for r in records]);a=np.array([r['ddq_rad_s2'] for r in records])
    np.testing.assert_allclose(times[:4],[.0005,.0055,.0105,.0155],atol=1e-12)
    np.testing.assert_allclose(np.diff(times),.005,atol=1e-12)
    assert np.all(np.max(abs(v),axis=0)<=np.array(project.control['max_velocity_rad_s'])+1e-8)
    assert np.all(np.max(abs(a),axis=0)<=np.array(project.control['max_acceleration_rad_s2'])+1e-8)
    assert np.all(np.max(abs(np.diff(a,axis=0)/.005),axis=0)<=np.array(project.control['max_jerk_rad_s3'])+1e-6)
    assert np.all(abs(np.diff(q,axis=0))<=np.array(project.control['max_velocity_rad_s'])*.005+1e-7)

def test_warmup_start_features_and_stale_lifecycle(project):
    pipe=InferencePipeline(project)
    rows=[json.loads(line) for line in (project.root/'examples/synthetic_swing.jsonl').read_text().splitlines()]
    for row in rows[:7]:
        t=row['control_time'];e=row['encoder'];pipe.encoders.add(Encoders(t,e['q'],e['dq']));pipe.observe(row['packet'],t)
        assert pipe.actor.start_time is None and pipe.actor.phase is False
    assert pipe.status=='ready'
    pipe.start_trial(.12);result=pipe.tick(.12)
    assert result['status']=='active' and result['policy']['features'].shape==(33,)
    assert result['policy']['features'][18]==0
    pipe.encoders.add(Encoders(.4,rows[0]['encoder']['q'],[0]*6))
    result=pipe.tick(.4);assert result['status']=='requires_reset' and result['references']==[]
    assert not pipe.observe(rows[20]['packet'],.4)
    pipe.reset();assert pipe.actor.start_time is None and pipe.tracker.filter.x is None

def test_wrong_home_no_automatic_motion(project):
    pipe=InferencePipeline(project);home=np.array(project.control['home_rad']);R=np.eye(3)*1e-5
    for t in [0,.02,.04,.06]:pipe.tracker.filter.update([.3,0,.4],t,R)
    pipe.encoders.add(Encoders(.06,home+[.2,0,0,0,0,0],[0]*6));pipe.status='ready'
    with pytest.raises(RuntimeError):pipe.start_trial(.06)
    assert pipe.actor.start_time is None

def test_original_simulator_golden_references(project):
    data=np.load(project.root/'validation/historical/planner_golden.npz')
    planner=ReferencePlanner(make_kinematics(project),project.control)
    for action,expected in zip(data['actions'],data['expected']):
        planner.step(action)
        actual=np.r_[planner.ik_goal,planner.q,planner.v,planner.a]
        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)

def test_portable_solver_profile_golden_and_bounds(project):
    data=np.load(project.root/'validation/historical/portable_planner_golden.npz')
    control=dict(project.control,solver_input_decimals=9)
    planner=ReferencePlanner(make_kinematics(project),control);refs=[]
    for action,expected in zip(data['actions'],data['expected']):
        result=planner.step(action);refs.extend(result['references'])
        np.testing.assert_allclose(np.r_[planner.ik_goal,planner.q,planner.v,planner.a],expected,atol=1e-10,rtol=0)
    v=np.array([r['dq_rad_s'] for r in refs]);a=np.array([r['ddq_rad_s2'] for r in refs])
    assert np.all(np.max(abs(v),axis=0)<=np.array(control['max_velocity_rad_s'])+1e-8)
    assert np.all(np.max(abs(a),axis=0)<=np.array(control['max_acceleration_rad_s2'])+1e-8)
    assert np.all(np.max(abs(np.diff(a,axis=0)/.005),axis=0)<=np.array(control['max_jerk_rad_s3'])+1e-6)
