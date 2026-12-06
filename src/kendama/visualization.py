"""Offline renderer with frame identities; no independent live-JPEG overlay."""
from collections import deque
from pathlib import Path
import cv2,numpy as np

class ReplayVideo:
    def __init__(self,path,fps=50):
        self.path=Path(path);self.writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(960,540))
        if not self.writer.isOpened():raise RuntimeError('Video encoder unavailable')
        self.pixels=deque(maxlen=150);self.predicted=deque(maxlen=30);self.geometry=None;self.q_history=deque(maxlen=350)
    def write(self,packet,result,tracker):
        # Canvas is schematic, not a photograph pretending to match service JSON.
        im=np.full((540,960,3),24,np.uint8)
        view=np.full((480,640,3),35,np.uint8)
        for row in packet['detections']:
            color=(40,235,70) if row['class_id']==0 else (0,180,255)
            p=tuple(np.rint(row['point_xy']).astype(int));cv2.drawMarker(view,p,color,cv2.MARKER_CROSS,12,1)
            cv2.putText(view,row['label'],(p[0]+8,p[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
            if row['class_id']==0:self.pixels.append(p)
        if len(self.pixels)>1:cv2.polylines(view,[np.asarray(self.pixels,np.int32)],False,(150,170,60),1)
        self.geometry=tracker.geometry
        if 'ball_estimate_m' in result:
            p=np.asarray(result['ball_estimate_m']);v=np.asarray(result['ball_velocity_estimate_m_s']);s=tracker.filter.state(packet['frame_time'])
            a=np.zeros(3) if s is None else s['acceleration'];points=[]
            for dt in np.linspace(0,.12,12):
                uv=self.geometry.project(p+v*dt+.5*a*dt**2,raw=packet['coordinates']=='raw_original_pixels')
                if uv is not None and np.isfinite(uv).all() and np.max(abs(uv))<10000:points.append(np.rint(uv).astype(int))
            if len(points)>1:cv2.polylines(view,[np.asarray(points,np.int32)],False,(240,130,60),2)
        im[45:525,:640]=view
        cv2.putText(im,'RGB keypoints + Kalman trajectory (offline replay)',(10,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1)
        text=[result['status'],packet.get('source','fixture'),f"frame {packet['frame_id']}",
              'Measured track: yellow','CA forecast: blue','NO MOTOR ACTUATION', 'Catch success: unverified']
        if 'policy' in result:
            text.extend([f"trial {result['policy']['elapsed_s']:.2f}s",f"ONNX {result['policy']['onnx_ms']:.2f}ms"])
            self.q_history.append(result['plan']['reference_end_q_rad'])
        for i,line in enumerate(text):
            cv2.putText(im,str(line)[:43],(655,55+i*24),cv2.FONT_HERSHEY_SIMPLEX,.42,(200,220,230),1)
        if len(self.q_history)>1:
            series=np.asarray(self.q_history);colors=[(0,200,255),(0,255,0),(255,150,80),(160,150,255),(200,200,0),(180,80,240)]
            for j in range(6):
                y=410-(series[:,j]-series[0,j])*140;x=np.linspace(655,945,len(y))
                cv2.polylines(im,[np.column_stack([x,np.clip(y,310,515)]).astype(np.int32)],False,colors[j],1)
            cv2.putText(im,'Six joint reference changes',(655,294),cv2.FONT_HERSHEY_SIMPLEX,.42,(220,220,220),1)
        self.writer.write(im)
    def close(self):self.writer.release()
