from collections import deque
from dataclasses import dataclass
import numpy as np

def vector(value,size,name):
    a=np.asarray(value,float)
    if a.shape!=(size,) or not np.isfinite(a).all():raise ValueError(f'Invalid {name}')
    return a.copy()

@dataclass(frozen=True)
class Encoders:
    t:float
    q:np.ndarray
    dq:np.ndarray
    span_s:float=0.
    def __post_init__(self):
        if not np.isfinite(self.t) or not np.isfinite(self.span_s) or self.span_s<0:raise ValueError('Invalid encoder timestamp')
        object.__setattr__(self,'q',vector(self.q,6,'URDF q'))
        object.__setattr__(self,'dq',vector(self.dq,6,'URDF dq'))

class EncoderBuffer:
    def __init__(self,max_gap=.06,max_span=.025):
        self.samples=deque(maxlen=300);self.max_gap=max_gap;self.max_span=max_span
    def add(self,sample):
        if sample.span_s>self.max_span:raise ValueError('Encoder acquisition span exceeds timing contract')
        if self.samples and sample.t<=self.samples[-1].t:raise ValueError('Encoder timestamps must increase')
        self.samples.append(sample)
    def at(self,t):
        if not np.isfinite(t):raise ValueError('Nonfinite frame timestamp')
        if not self.samples or t<self.samples[0].t or t>self.samples[-1].t:
            return None
        for b in reversed(self.samples):
            if abs(b.t-t)<1e-9:return b
        for a,b in zip(self.samples,list(self.samples)[1:]):
            if a.t<t<b.t:
                if b.t-a.t>self.max_gap:return None
                w=(t-a.t)/(b.t-a.t)
                return Encoders(t,(1-w)*a.q+w*b.q,(1-w)*a.dq+w*b.dq,max(a.span_s,b.span_s))
        return None
    def current(self,t):
        if not self.samples:return None
        last=self.samples[-1]
        if not 0<=t-last.t<=self.max_gap:return None
        return last

def packet_from_service(report,observation_mode='raw'):
    if report.get('backend')!='S600 BPU / hbm_runtime':raise ValueError('Unexpected YOLO backend')
    if report.get('error'):raise ValueError('YOLO service: '+str(report['error']))
    # The board service can publish held/predicted 2D tracks in detections.
    # Only a detector measurement may update the 3D filter's measurement time.
    if observation_mode=='tracked_image':
        detections=[]
        for original in report['detections']:
            row=dict(original);state=row.get('track_state')
            if state=='detected' and row.get('measurement_valid') is True and row.get('measurement_point_xy') is not None:
                row['image_source']='yolo';detections.append(row)
            elif state=='flow' and row.get('class_id')==0 and row.get('measurement_valid') is False:
                row['image_source']='optical_flow';detections.append(row)
            # Pure predictions never update the metric filter or its seen time.
        measurement_source='optimized_yolo_and_current_image_flow'
    elif observation_mode!='raw':raise ValueError('Unknown image observation mode')
    elif 'raw_detections' in report:
        detections=[dict(row) for row in report['raw_detections']]
        measurement_source='raw_detections'
    else:
        detections=[]
        for row in report['detections']:
            tracked=any(k in row for k in ('measurement_valid','track_state','prediction_age_ms','measurement_point_xy'))
            if tracked:
                if row.get('measurement_valid') is not True or row.get('measurement_point_xy') is None:continue
                row=dict(row,point_xy=row['measurement_point_xy'])
            detections.append(dict(row))
        measurement_source='confirmed_measurements_or_legacy_untracked'
    packet={'frame_id':str(report['source_frame_id']),'frame_time':int(report['source_frame_id'])/1e9,
            'width':report['width'],'height':report['height'],'coordinates':'raw_original_pixels',
            'detections':detections,'source':'S600 BPU / hbm_runtime',
            'measurement_source':measurement_source}
    validate_packet(packet)
    return packet

def validate_packet(packet):
    if (packet['width'],packet['height'])!=(640,480):raise ValueError('Calibration requires original 640x480 pixels')
    if packet.get('coordinates') not in ['raw_original_pixels','undistorted_original_pixels']:
        raise ValueError('Coordinates must be original pixels, not network letterbox pixels')
    if not np.isfinite(packet['frame_time']) or packet['frame_time']<0:raise ValueError('Invalid frame time')
    for row in packet['detections']:
        cid=row['class_id']
        if type(cid) is not int or cid not in (0,1) or row['label']!=['ball','cup_target'][cid]:
            raise ValueError('Class mapping mismatch')
        vector(row['bbox_xyxy'],4,'box');vector(row['point_xy'],2,'keypoint')
        if row.get('image_source')=='optical_flow':
            if (row.get('track_state')!='flow' or row.get('measurement_valid') is not False or
                row.get('observation_source') not in ('flow','optical_flow') or
                row.get('confidence') is not None or row.get('point_confidence') is not None):
                raise ValueError('Invalid flow provenance')
            q=row['flow_quality'];age=q['age_ms'];prediction_age=row['prediction_age_ms']
            if (type(q['points']) is not int or q['points']<4 or not np.isfinite(q['fb_error_px']) or
                not 0<=q['fb_error_px']<=1.5 or not np.isfinite(q['inlier_ratio']) or
                not .6<=q['inlier_ratio']<=1 or not np.isfinite(age) or not 0<=age<=100 or
                not np.isfinite(prediction_age) or not 0<=prediction_age<=100 or abs(age-prediction_age)>.1):
                raise ValueError('Invalid or expired flow quality')
        else:
            for k in ['confidence','point_confidence']:
                if not np.isfinite(row[k]) or not 0<=row[k]<=1:raise ValueError('Invalid confidence')
        if row.get('image_source') in ('yolo','optical_flow') and row['class_id']==0:
            if type(row.get('track_id')) is not int or row['track_id']<1:raise ValueError('Missing optimized ball track id')
            variance=vector(row['position_variance_xy'],2,'image position variance')
            if np.any(variance<=0):raise ValueError('Positive image variance required')
        box=row['bbox_xyxy']
        if box[2]<box[0] or box[3]<box[1]:raise ValueError('Inverted box')

def jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    return value
