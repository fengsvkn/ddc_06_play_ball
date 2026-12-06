import time
import numpy as np
import onnxruntime as ort
from .contracts import vector

FEATURE_SCHEMA=[
    ('0:3','ball_position_estimate_m'),('3:6','ball_velocity_estimate_m_s'),
    ('6:9','anchor_fk_m'),('9:12','anchor_encoder_velocity_m_s'),
    ('12:15','last_command_target_m'),('15:18','trial_initial_cup_m'),
    ('18','elapsed_s'),('19','estimated_rising_launch'),('20','estimated_tie_anchor_distance_m'),
    ('21','phase_memory'),('22:25','aim_memory_m'),('25','catch_lock_estimate'),
    ('26','rope_length_m'),('27','ever_had_estimate'),('28','observation_age_s'),
    ('29:32','ball_position_estimate_m_duplicate'),('32','elapsed_lt_0_6')]

class VisualActor:
    def __init__(self,path):
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        i=self.session.get_inputs()
        if len(i)!=1 or i[0].name!='features' or i[0].shape[-1]!=33 or i[0].type!='tensor(float)':raise ValueError('Wrong policy input contract')
        if [o.name for o in self.session.get_outputs()]!=['action','next_phase','next_aim']:raise ValueError('Wrong policy output contract')
        if self.session.get_modelmeta().custom_metadata_map.get('policy_kind')!='trajectory_rgb_residual':raise ValueError('Unsupported policy kind')
        self.reset()
    def reset(self):
        self.start_time=None;self.initial_cup=None;self.initial_ball=None
        self.phase=False;self.phase_time=None;self.aim=np.zeros(3);self.catch_lock=False;self.ever_launched=False
    def start(self,t,cup,ball):
        self.reset();self.start_time=float(t);self.initial_cup=vector(cup,3,'initial cup');self.initial_ball=vector(ball,3,'initial estimated ball')
    def infer(self,t,state,anchor,anchor_velocity,cup,command_target,rope_length):
        if self.start_time is None:raise RuntimeError('Explicit trial start required after tracking warmup')
        if not state['valid']:raise RuntimeError('Valid tracked ball required')
        elapsed=t-self.start_time
        if not np.isfinite(elapsed) or elapsed<0:raise ValueError('Invalid trial time')
        p=state['position'];v=state['velocity']
        launched=p[2]-self.initial_ball[2]>.10 and v[2]>.5
        self.ever_launched|=bool(launched)
        if self.phase_time is not None and elapsed-self.phase_time>.25 and np.linalg.norm(p-cup)<.055 and v[2]<.2:self.catch_lock=True
        rope=float(np.linalg.norm(p+[0,0,.03]-anchor))
        f=np.r_[p,v,anchor,anchor_velocity,command_target,self.initial_cup,elapsed,float(launched),rope,
                float(self.phase),self.aim,float(self.catch_lock),rope_length,1.,state['age_s'],p,
                float(np.float32(elapsed)<.6)].astype(np.float32)
        if f.shape!=(33,) or not np.isfinite(f).all():raise ValueError('Invalid 33D feature vector')
        before=time.perf_counter();action,phase,aim=self.session.run(None,{'features':f[None]})
        inference_ms=(time.perf_counter()-before)*1000
        if any(not np.isfinite(x).all() for x in [action,phase,aim]):raise RuntimeError('Nonfinite model output')
        next_phase=bool(phase[0,0]>.5)
        if next_phase and not self.phase:self.phase_time=elapsed
        self.phase=next_phase;self.aim=vector(aim[0],3,'next aim')
        return vector(action[0],3,'action'),{'features':f,'phase':self.phase,'aim':self.aim.copy(),
              'elapsed_s':elapsed,'catch_lock_estimate':self.catch_lock,'onnx_ms':inference_ms,
              'catch_success':None,'estimated_slack_flight':self.ever_launched and rope<rope_length-.01}
