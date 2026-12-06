"""Finite RGB dropout bridge. Predictions never advance the observation clock.

Depth still comes from the calibrated swing-plane prior. This is a model
estimate, not a depth measurement or evidence of a catch.
"""
import numpy as np
from collections import deque


class DropoutBridge:
    def __init__(self,config,rope_length):
        self.horizon=float(config['max_prediction_age_s'])
        self.max_sigma=float(config['max_position_sigma_m'])
        self.recovery=float(config['recovery_blend_s'])
        self.gate=float(config['reacquire_distance_m'])
        self.length=float(rope_length)
        if not (0<self.horizon<=1 and 0<self.max_sigma<=.3 and
                0<self.recovery<=.3 and 0<self.gate<=.2 and self.length>0):
            raise ValueError('Invalid dropout bridge configuration')
        self.reset()

    def reset(self):
        self.seed=None;self.seed_anchor=None;self.seen=None;self.correction=None
        self.anchors=deque(maxlen=200)

    def record_anchor(self,t,anchor,velocity):
        if not self.anchors or t>self.anchors[-1][0]+1e-9:
            self.anchors.append((float(t),np.asarray(anchor,float).copy(),np.asarray(velocity,float).copy()))

    def remember(self,filter,anchor,before=None):
        s=filter.state(filter.last_seen)
        if s is None or not s['valid']:return
        if before is not None and before['valid'] and before['age_s']>=.10:
            # Blend estimates separately; the display correction is never
            # differentiated into an artificial measured ball velocity.
            self.correction=(filter.last_seen,before['position']-s['position'],
                             before['velocity']-s['velocity'])
        self.seed={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in s.items()}
        self.seed_anchor=np.asarray(anchor,float).copy();self.seen=filter.last_seen

    def state(self,t,anchor,anchor_velocity):
        if self.seed is None:return None
        age=float(t-self.seen)
        if not np.isfinite(age) or age<0:return None
        if age>self.horizon:return None
        p=self.seed['position'].copy();v=self.seed['velocity'].copy()
        anchor=np.asarray(anchor,float);av=np.asarray(anchor_velocity,float)
        if not np.isfinite(np.r_[p,v,anchor,av]).all():return None
        # Use the measured encoder anchor history throughout the gap, including
        # changes of direction. Do not assume one linear path over the whole gap.
        self.record_anchor(t,anchor,av)
        n=max(1,int(np.ceil(age/.01)));dt=age/n
        samples=[r for r in self.anchors if self.seen-1e-8<=r[0]<=t+1e-8]
        if not samples or samples[0][0]>self.seen+1e-8:samples.insert(0,(self.seen,self.seed_anchor,av))
        ts=np.array([r[0] for r in samples]);aps=np.array([r[1] for r in samples]);avs=np.array([r[2] for r in samples])
        step_times=self.seen+dt*np.arange(1,n+1)
        path=np.column_stack([np.interp(step_times,ts,aps[:,j]) for j in range(3)])
        velocities=np.column_stack([np.interp(step_times,ts,avs[:,j]) for j in range(3)])
        for i in range(n if age>1e-8 else 0):
            v[2]-=9.81*dt;p+=v*dt
            a=path[i];av_path=velocities[i]
            tie=p+np.array([0.,0.,.03]);r=tie-a;distance=float(np.linalg.norm(r))
            if distance>self.length:
                direction=r/distance;p=a+direction*self.length-[0,0,.03]
                outward=float((v-av_path)@direction)
                if outward>0:v-=outward*direction
        cov=self.seed['covariance'].copy()
        # Model error increases with elapsed time. Includes unknown anchor path,
        # unobserved depth and acceleration; no certainty gained from projection.
        variance=(.08*age+.35*age**2)**2
        cov[:3,:3]+=np.eye(3)*variance
        cov[3:6,3:6]+=np.eye(3)*(2.*age)**2
        if self.correction is not None:
            start,dp,dv=self.correction;u=(t-start)/self.recovery
            if 0<=u<1:
                weight=1-(10*u**3-15*u**4+6*u**5)
                p+=weight*dp;v+=weight*dv
                cov[:3,:3]+=np.outer(dp,dp)*(1-u)**2
        sigma=float(np.sqrt(np.linalg.eigvalsh(cov[:3,:3]).max()))
        return {'position':p,'velocity':v,'acceleration':np.array([0.,0.,-9.81]),
                'covariance':cov,'age_s':age,'valid':sigma<=self.max_sigma,
                'estimate_source':'dynamics_prediction' if age>=.05 else 'short_forecast',
                'position_sigma_m':sigma,'prediction_confidence':max(0.,1-age/self.horizon)*max(0.,1-sigma/self.max_sigma),
                'last_observation_time':self.seen,
                'assumption':'RGB swing-plane depth prior; slack gravity / taut inextensible tether; no contact observation'}

    def resume_filter(self,filter,state,t):
        """Transport a prior, never count it as a measurement or refresh seen."""
        filter.x=np.r_[state['position'],state['velocity'],state['acceleration']]
        filter.P=state['covariance'].copy();filter.t=t-1e-7
        # last_seen and accepted remain exactly the last real image observations.
