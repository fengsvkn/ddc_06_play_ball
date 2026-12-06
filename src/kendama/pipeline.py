from .kinematics import make_kinematics
from .contracts import EncoderBuffer
from .tracking import KeypointTracker
from .policy import VisualActor
from .planner import ReferencePlanner
import numpy as np

class InferencePipeline:
    def __init__(self,project):
        self.project=project;r=project.runtime
        self.kin=make_kinematics(project)
        self.tracker=KeypointTracker(project,self.kin);self.actor=VisualActor(project.path(r['policy_model']))
        self.planner=ReferencePlanner(self.kin,project.control)
        self.encoders=EncoderBuffer(r['encoder_max_age_s'],r['encoder_max_span_s'])
        self.status='warming_up';self.reason=None;self.last_tick=None
    def reset(self):
        # Encoder clock history remains valid; trial memory and ball association reset.
        self.tracker.reset();self.actor.reset();self.planner.reset()
        self.status='warming_up';self.reason=None;self.last_tick=None
    def abort(self,reason):
        self.status='requires_reset';self.reason=str(reason)
    def observe(self,packet,now):
        if self.status=='active':
            state=self.tracker.state(now,self.encoders.current(now))
            if state is None or not state['valid']:self.abort('ball_track_stale')
        if self.status in ['requires_reset','finished']:return False
        age=now-packet['frame_time']
        if not 0<=age<=self.project.runtime['max_frame_age_s']:
            self.reason='frame_clock_or_age_invalid';return False
        frame_encoders=self.encoders.at(packet['frame_time'])
        if frame_encoders is None:self.reason='waiting_for_encoder_bracket';return False
        accepted=self.tracker.observe(packet,frame_encoders)
        if self.status!='active':
            state=self.tracker.state(now,self.encoders.current(now))
            self.status='ready' if state is not None and state['valid'] else 'warming_up'
        if accepted:self.reason=None
        return accepted
    def start_trial(self,now):
        e=self.encoders.current(now);state=self.tracker.state(now,e)
        if self.status!='ready' or state is None or not state['valid'] or e is None:
            raise RuntimeError('Warmup requires fresh ball tracking and timestamped encoders')
        home=np.asarray(self.project.control['home_rad'])
        if np.max(abs(e.q-home))>self.project.runtime['trial_start_home_tolerance_rad']:
            raise RuntimeError('Trial pose differs from trained home; no automatic return motion')
        self.planner.reset();self.actor.start(now,self.planner.start,state['position'])
        self.last_tick=None;self.status='active';self.reason=None
    def tick(self,now):
        if self.status!='active':return {'status':self.status,'reason':self.reason,'actuation':False,'references':[]}
        e=self.encoders.current(now);state=self.tracker.state(now,e)
        if e is None:self.abort('encoder_state_stale')
        elif state is None or not state['valid']:self.abort('ball_track_stale')
        elif self.last_tick is not None and abs((now-self.last_tick)-.02)>.008:self.abort('policy_tick_timing_gap')
        elif abs((now-self.actor.start_time)-self.planner.time)>.008:self.abort('policy_reference_clock_drift')
        elif now-self.actor.start_time>=self.project.control['horizon_s']-1e-8:self.status='finished'
        if self.status!='active':return {'status':self.status,'reason':self.reason,'actuation':False,'references':[]}
        anchor,av,cup=self.kin.anchor(e.q,e.dq,self.project.control['anchor_offset_cup_m'])
        try:
            action,info=self.actor.infer(now,state,anchor,av,cup,self.planner.command,self.project.control['rope_length_m'])
            plan=self.planner.step(action)
        except (ValueError,RuntimeError) as error:
            self.abort(error);return {'status':self.status,'reason':self.reason,'actuation':False,'references':[]}
        self.last_tick=now
        return {'status':self.status,'action':action,'policy':info,'plan':plan,'tracking':self.tracker.diagnostic,
                'ball_estimate_m':state['position'],'ball_velocity_estimate_m_s':state['velocity'],
                'estimate_source':state.get('estimate_source','image_kalman'),
                'prediction_confidence':state.get('prediction_confidence'),
                'position_sigma_m':state.get('position_sigma_m'),
                'forecast':self.tracker.filter.landing(now,self.actor.initial_cup[2]+self.project.control['catch_plane_offset_m'],info['estimated_slack_flight']),
                'frame_age_s':state['age_s'],'encoder_age_s':now-e.t,'actuation':False}
