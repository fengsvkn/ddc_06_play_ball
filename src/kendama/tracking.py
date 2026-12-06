from collections import deque
import cv2
import numpy as np
from .config import read_json
from .contracts import validate_packet
from .kalman import BallKalman

class CameraGeometry:
    def __init__(self,path,plane_sigma_m=.01,pixel_sigma_px=2.):
        c=read_json(path);i=c['opencv_intrinsics']['intrinsics'];d=c['opencv_intrinsics']['distortion']
        self.K=np.array([[i['fx'],0,i['cx']],[0,i['fy'],i['cy']],[0,0,1.]])
        self.dist=np.array([d[k] for k in ['k1','k2','p1','p2','k3','k4','k5','k6']])
        self.WTC=np.array(c['B_T_C']['matrix_4x4']);self.WTC[:3,3]+=c['base_to_sim_world_translation_m']
        self.plane_sigma=plane_sigma_m;self.pixel_sigma=pixel_sigma_px
    def undistort(self,uv):
        return cv2.undistortPoints(np.asarray(uv,float).reshape(1,1,2),self.K,self.dist,P=self.K).reshape(2)
    def distort(self,uv):
        ray=np.linalg.solve(self.K,np.r_[uv,1.])
        return cv2.projectPoints(ray.reshape(1,3),np.zeros(3),np.zeros(3),self.K,self.dist)[0].reshape(2)
    def project(self,p,raw=True):
        C=self.WTC[:3,:3].T@(np.asarray(p)-self.WTC[:3,3])
        if not np.isfinite(C).all() or C[2]<=0:return None
        if raw:return cv2.projectPoints(C.reshape(1,3),np.zeros(3),np.zeros(3),self.K,self.dist)[0].reshape(2)
        return (self.K@C)[:2]/C[2]
    def on_plane(self,uv,plane_y):
        ray=self.WTC[:3,:3]@np.linalg.solve(self.K,np.r_[uv,1.]);o=self.WTC[:3,3]
        if abs(ray[1])<1e-4:return None
        depth=(plane_y-o[1])/ray[1]
        if not .1<depth<3.:return None
        return o+depth*ray
    def covariance(self,uv,plane_y,confidence):
        derivatives=[]
        for step in np.eye(2)*.25:
            a=self.on_plane(uv+step,plane_y);b=self.on_plane(uv-step,plane_y)
            if a is None or b is None:return None
            derivatives.append((a-b)/.5)
        a=self.on_plane(uv,plane_y+.0001);b=self.on_plane(uv,plane_y-.0001)
        if a is None or b is None:return None
        J=np.column_stack(derivatives);plane_j=(a-b)/.0002
        sigma=self.pixel_sigma*(1+max(0,.5-confidence)*2)
        return J@J.T*sigma**2+np.outer(plane_j,plane_j)*self.plane_sigma**2+np.eye(3)*1e-6

class KeypointTracker:
    def __init__(self,project,kin):
        r=project.runtime;self.kin=kin;self.control=project.control
        self.geometry=CameraGeometry(project.path(r['calibration']),r['plane_sigma_m'],r['pixel_sigma_px'])
        self.filter=BallKalman(r['kalman_jerk_density'],r['kalman_gate_squared'],r['max_frame_age_s'],r['min_track_observations'])
        self.reset()
    def reset(self):
        self.filter.reset();self.plane_y=None;self.last_frame=None;self.last_id=None
        self.history=deque(maxlen=240);self.diagnostic={};self.accepted_frames=0
    def observe(self,packet,encoders):
        validate_packet(packet);t=packet['frame_time']
        if self.last_frame is not None and t<=self.last_frame:return False
        if abs(encoders.t-t)>1e-6:raise ValueError('Encoder state must be interpolated to frame time')
        self.last_frame=t;self.last_id=packet['frame_id']
        anchor,_,cup=self.kin.anchor(encoders.q,encoders.dq,self.control['anchor_offset_cup_m'])
        if self.plane_y is None:self.plane_y=float(anchor[1])
        raw=packet['coordinates']=='raw_original_pixels';expected=self.geometry.project(cup,raw=raw)
        cups=[r for r in packet['detections'] if r['class_id']==1 and r['confidence']>=.25 and r['point_confidence']>=.5]
        cup_row=min(cups,key=lambda r:np.linalg.norm(np.array(r['point_xy'])-expected)) if cups and expected is not None else None
        cup_error=None if cup_row is None else float(np.linalg.norm(np.array(cup_row['point_xy'])-expected))
        self.diagnostic={'cup_reprojection_error_px':cup_error,'cup_fk_pixel':expected,
                         'frame_id':self.last_id,'depth_source':'initial swing-plane installation prior, not measured depth'}
        prior=self.filter.state(t);candidates=[]
        for row in packet['detections']:
            if row['class_id']!=0 or row['confidence']<.15 or row['point_confidence']<.5:continue
            uv=np.asarray(row['point_xy'],float)
            if not 0<=uv[0]<640 or not 0<=uv[1]<480:continue
            uv=self.geometry.undistort(uv) if raw else uv
            p=self.geometry.on_plane(uv,self.plane_y)
            if p is None or np.linalg.norm(p-anchor)>.42:continue
            cov=self.geometry.covariance(uv,self.plane_y,row['confidence'])
            if cov is None:continue
            if prior is None:
                distance=float(np.linalg.norm(p-(anchor+[0,0,-.28])))
                if distance>.15:continue
                cost=distance/.05-row['confidence']*.1
            else:
                delta=p-prior['position'];cost=float(delta@np.linalg.solve(prior['covariance'][:3,:3]+cov,delta))-.1*row['confidence']
            candidates.append((cost,row,uv,p,cov))
        if not candidates:
            self.diagnostic['reason']='no_associated_ball';self.history.append({'t':t,'valid':False});return False
        _,row,uv,p,cov=min(candidates,key=lambda x:x[0]);accepted,info=self.filter.update(p,t,cov)
        self.diagnostic.update(info,accepted=accepted,ball_detection=row)
        if accepted:self.accepted_frames+=1
        self.history.append({'t':t,'valid':accepted,'uv':uv.tolist(),'position_m':p.tolist()})
        return accepted
