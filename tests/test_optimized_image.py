import copy
import numpy as np
import pytest
from kendama.contracts import Encoders,packet_from_service
from kendama.kinematics import make_kinematics
from kendama.tracking import KeypointTracker

def report(t,uv,state='detected',track_id=7,age_ms=0):
    flow=state=='flow';pred=state=='predicted'
    row={'class_id':0,'label':'ball','point_xy':list(uv),'bbox_xyxy':[uv[0]-10,uv[1]-10,uv[0]+10,uv[1]+10],
         'confidence':None if flow or pred else .8,'point_confidence':None if flow or pred else .95,
         'measurement_point_xy':None if flow or pred else [uv[0]+1,uv[1]+1],
         'track_state':state,'measurement_valid':not(flow or pred),'track_id':track_id,
         'position_variance_xy':[9.,9.],'prediction_age_ms':age_ms,
         'observation_source':'optical_flow' if flow else 'kalman_prediction' if pred else 'yolo'}
    if flow:row['flow_quality']={'points':8,'fb_error_px':.2,'inlier_ratio':.9,'age_ms':age_ms}
    return {'backend':'S600 BPU / hbm_runtime','error':None,'source_frame_id':str(round(t*1e9)),
            'width':640,'height':480,'detections':[row],'raw_detections':[]}

def test_optimized_mode_uses_track_not_raw_or_measurement_pixel():
    r=report(10,[300,330]);r['raw_detections']=[dict(r['detections'][0],point_xy=[100,100])]
    assert packet_from_service(r)['detections'][0]['point_xy']==[100,100]
    p=packet_from_service(r,'tracked_image')
    assert p['detections'][0]['point_xy']==[300,330]
    assert p['detections'][0]['measurement_point_xy']==[301,331]
    f=packet_from_service(report(10,[300,330],'flow',age_ms=20),'tracked_image')['detections'][0]
    assert f['confidence'] is None and f['image_source']=='optical_flow' and f['measurement_valid'] is False
    assert packet_from_service(report(10,[300,330],'predicted',age_ms=20),'tracked_image')['detections']==[]

@pytest.mark.parametrize('change',[{'age_ms':101},{'points':3},{'fb_error_px':float('nan')},{'inlier_ratio':.4}])
def test_flow_quality_contract(change):
    r=report(10,[300,330],'flow',age_ms=20);r['detections'][0]['flow_quality'].update(change)
    with pytest.raises(ValueError):packet_from_service(r,'tracked_image')

def test_image_flow_needs_yolo_identity_and_cannot_extend_it(project):
    kin=make_kinematics(project);tracker=KeypointTracker(project,kin)
    q=np.asarray(project.control['home_rad']);dq=np.zeros(6)
    anchor,_,_=kin.anchor(q,dq,project.control['anchor_offset_cup_m'])
    uv=tracker.geometry.project(anchor+[0,0,-.28])
    def observe(t,state='detected',track_id=7,age_ms=0):
        return tracker.observe(packet_from_service(report(t,uv,state,track_id,age_ms),'tracked_image'),Encoders(t,q,dq))
    assert not observe(10,'flow',age_ms=20)  # Cannot initialize from held flow.
    for t in [10.02,10.04,10.06,10.08]:assert observe(t)
    last=tracker.last_yolo
    assert observe(10.1,'flow',age_ms=20)
    assert tracker.last_yolo==last and tracker.filter.last_seen==10.1
    assert not observe(10.12,'flow',track_id=8,age_ms=40)
    assert not observe(10.19,'flow',age_ms=100)  # Independently checks local YOLO age.
    before=tracker.filter.last_seen
    assert not observe(10.20,'predicted',age_ms=40)
    assert tracker.filter.last_seen==before
    assert observe(10.22,track_id=8)
    assert tracker.filter.accepted==1 and not tracker.filter.state(10.22)['valid']
    assert tracker.service_track_id==8 and tracker.diagnostic['service_track_reset']
