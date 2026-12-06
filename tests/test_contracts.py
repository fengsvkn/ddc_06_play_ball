import json
import numpy as np
import pytest
from kendama.contracts import Encoders,EncoderBuffer,packet_from_service,validate_packet
from kendama.ports.yolo_decode import inputs_for_bgr,detect

def test_encoder_interpolation_and_clock():
    b=EncoderBuffer();b.add(Encoders(10,np.zeros(6),np.zeros(6)));b.add(Encoders(10.02,np.ones(6),np.ones(6)))
    np.testing.assert_allclose(b.at(10.01).q,.5)
    assert b.at(0) is None and b.at(10.03) is None and b.current(11) is None
    with pytest.raises(ValueError):b.add(Encoders(10.01,np.zeros(6),np.zeros(6)))
    with pytest.raises(ValueError):b.add(Encoders(10.04,np.zeros(6),np.zeros(6),.1))
    with pytest.raises(ValueError):Encoders(0,[0]*7,[0]*6)

def test_real_service_mapping(project):
    r=json.loads((project.root/'examples/real_static_detection.json').read_text(encoding='utf-8'))
    p=packet_from_service(r);assert all(d['class_id']==1 for d in p['detections'])
    assert p['frame_time']==int(r['source_frame_id'])/1e9
    r['width']=6400
    with pytest.raises(ValueError):packet_from_service(r)
    p['detections'][0]['label']='ball'
    with pytest.raises(ValueError):validate_packet(p)

def test_nv12_letterbox_and_keypoint_backmap():
    y,uv,meta=inputs_for_bgr(np.zeros((480,640,3),np.uint8))
    assert y.shape==(1,640,640,1) and uv.shape==(1,320,320,2)
    assert y.dtype==uv.dtype==np.uint8
    assert meta['left']==0 and meta['top']==80 and meta['ratio']==1
    outputs=[]
    for h in [80,40,20]:outputs.extend([np.full((1,h,h,2),-20,np.float32),np.zeros((1,h,h,64),np.float32),np.zeros((1,h,h,3),np.float32)])
    outputs[0][0,40,40,0]=10;outputs[2][0,40,40,2]=10
    rows=detect(outputs,meta);assert len(rows)==1 and rows[0]['class_id']==0
    np.testing.assert_allclose(rows[0]['point_xy'],[320,240],atol=1e-6)

def test_service_predictions_never_become_measurements(project):
    r=json.loads((project.root/'examples/real_static_detection.json').read_text(encoding='utf-8'))
    original=dict(r['detections'][0])
    tracked=dict(original,measurement_valid=False,track_state='predicted',prediction_age_ms=150)
    r['detections']=[tracked];r['raw_detections']=[]
    assert packet_from_service(r)['detections']==[]
    r['raw_detections']=[original]
    assert packet_from_service(r)['detections'][0]['point_xy']==original['point_xy']
    del r['raw_detections']
    assert packet_from_service(r)['detections']==[]
    tracked['measurement_valid']=True;tracked['measurement_point_xy']=[123.,234.]
    assert packet_from_service(r)['detections'][0]['point_xy']==[123.,234.]
    del tracked['measurement_point_xy']
    assert packet_from_service(r)['detections']==[]
