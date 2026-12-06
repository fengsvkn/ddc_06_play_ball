"""Create labelled measurement fixtures. Generated 3-D data never enters actor."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from kendama.config import Project
from kendama.kinematics import Kinematics
from kendama.tracking import CameraGeometry
from kendama.contracts import jsonable

def row(uv,cid=0,radius=14.):
    u,v=map(float,uv)
    return {'class_id':cid,'label':['ball','cup_target'][cid],'confidence':.9,
            'point_confidence':.98,'point_xy':[u,v],'bbox_xyxy':[u-radius,v-radius,u+radius,v+radius]}
def packet(t,detections,source,space='raw_original_pixels'):
    return {'frame_id':str(round(t*1e9)),'frame_time':float(t),'width':640,'height':480,
            'coordinates':space,'detections':detections,'source':source}
def main():
    p=Project(ROOT);kin=Kinematics(p.path(p.runtime['kinematics']));g=CameraGeometry(p.path(p.runtime['calibration']))
    home=np.array(p.control['home_rad']);anchor,_,cup=kin.anchor(home,np.zeros(6),p.control['anchor_offset_cup_m'])
    rng=np.random.default_rng(42)
    with (ROOT/'examples/synthetic_swing.jsonl').open('w',encoding='utf-8') as f:
        for t in np.arange(0,3.02,.02):
            angle=.36*np.sin(2*np.pi*.95*t);position=anchor+[.25*np.sin(angle),0,-.25*np.cos(angle)-.03]
            uv=g.project(position)+rng.normal(0,.6,2)
            detections=[row(uv),row(g.project(cup),1)]
            if .92<=t<=.96:detections=detections[1:] # Short recoverable dropout.
            if abs(t-1.4)<.005:detections.append(row([590,20])) # False distant detection.
            frame=packet(t,detections,'SYNTHETIC_SWING_NOT_HBM')
            data={'control_time':float(t),'encoder':{'t':float(t),'q':home.tolist(),'dq':[0.]*6},
                  'packet':frame,'begin_trial':abs(t-.12)<.005}
            f.write(json.dumps(jsonable(data))+'\n')
    recorded=np.load(ROOT/'examples/historical_rgb_encoders.npz');enc=recorded['encoders'];pixels=recorded['camera_pixels']
    with (ROOT/'examples/historical_pixels.jsonl').open('w',encoding='utf-8') as f:
        for t in np.arange(0,3.3,.02):
            q=[np.interp(t,enc[:,0],enc[:,j+1],left=home[j]) for j in range(6)]
            dq=[np.interp(t,enc[:,0],enc[:,j+7],left=0.) for j in range(6)]
            indices=np.flatnonzero(pixels[:,0]<=t+1e-8)
            stamp,u,v,r,valid=pixels[indices[-1]]
            frame=packet(stamp,[row([u,v],radius=r)] if valid else [],'HISTORICAL_RGB_PIXELS_NOT_HBM','undistorted_original_pixels')
            data={'control_time':float(t),'encoder':{'t':float(t),'q':q,'dq':dq},'packet':frame,
                  'begin_trial':abs(t-.12)<.005}
            f.write(json.dumps(jsonable(data))+'\n')
    static=json.loads((ROOT/'examples/real_static_detection.json').read_text(encoding='utf-8'))
    from kendama.contracts import packet_from_service
    frame=packet_from_service(static)
    # Original real snapshot has no ball; replay identity is rebased, not live.
    with (ROOT/'examples/real_ball_missing.jsonl').open('w',encoding='utf-8') as f:
        for t in np.arange(0,.4,.02):
            copy=frame.copy();copy['frame_time']=float(t);copy['frame_id']=str(round(t*1e9));copy['source']='REAL_STATIC_DETECTIONS_REBASED_NO_ENCODER_CAPTURE'
            f.write(json.dumps({'control_time':float(t),'encoder':{'t':float(t),'q':home.tolist(),'dq':[0.]*6},
                                'packet':copy,'begin_trial':True})+'\n')
    print('Generated synthetic, historical pixel, and missing-ball fixtures.')
if __name__=='__main__':main()
