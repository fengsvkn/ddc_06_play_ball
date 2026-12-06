"""Constant-acceleration state, jerk process noise, Joseph covariance update."""
import numpy as np
from .contracts import vector

class BallKalman:
    def __init__(self,jerk_density=4000.,gate_squared=25.,max_age_s=.2,min_observations=4):
        self.jerk_density=jerk_density;self.gate_squared=gate_squared
        self.max_age_s=max_age_s;self.min_observations=min_observations;self.reset()
    def reset(self):
        self.x=None;self.P=None;self.t=None;self.last_seen=None
        self.accepted=0;self.rejected=0;self.duplicates=0
    def transition(self,dt):
        if not np.isfinite(dt) or dt<0 or dt>self.max_age_s+1e-8:raise ValueError('Filter prediction interval out of bounds')
        I=np.eye(3);F=np.eye(9);F[:3,3:6]=dt*I;F[:3,6:]=dt*dt/2*I;F[3:6,6:]=dt*I
        block=np.array([[dt**5/20,dt**4/8,dt**3/6],[dt**4/8,dt**3/3,dt**2/2],[dt**3/6,dt**2/2,dt]])
        return F,self.jerk_density*np.kron(block,I)
    def forecast(self,t):
        if self.x is None:return None
        dt=t-self.t
        if not np.isfinite(t) or dt<-1e-8:raise ValueError('Prediction time precedes filter state')
        if dt>self.max_age_s:return None
        F,Q=self.transition(max(0,dt));P=F@self.P@F.T+Q
        return F@self.x,(P+P.T)/2
    def state(self,t):
        value=self.forecast(t)
        if value is None:return None
        x,P=value;age=t-self.last_seen
        return {'position':x[:3],'velocity':x[3:6],'acceleration':x[6:],
                'covariance':P,'age_s':age,'valid':self.accepted>=self.min_observations and 0<=age<self.max_age_s}
    def update(self,p,t,R):
        p=vector(p,3,'metric observation');R=np.asarray(R,float)
        if not np.isfinite(t) or R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R,R.T) or np.linalg.eigvalsh(R).min()<=0:
            raise ValueError('Finite time and symmetric positive definite measurement covariance required')
        if self.t is not None and t<=self.t+1e-9:
            self.duplicates+=1;return False,{'reason':'duplicate_or_out_of_order'}
        gap=self.t is not None and t-self.t>self.max_age_s
        if self.x is None or gap:
            self.reset();self.x=np.r_[p,np.zeros(6)];self.P=np.diag([1.]*3+[4.]*3+[900.]*3)
            self.P[:3,:3]=R;self.t=t;self.last_seen=t;self.accepted=1
            return True,{'reason':'reinitialized_after_gap' if gap else 'initialized','innovation_squared':0.}
        x,P=self.forecast(t);delta=p-x[:3];S=P[:3,:3]+R;score=float(delta@np.linalg.solve(S,delta))
        if score>self.gate_squared:
            self.rejected+=1;return False,{'reason':'innovation_outlier','innovation_squared':score}
        K=np.linalg.solve(S,P[:,:3].T).T;A=np.eye(9);A[:,:3]-=K
        self.x=x+K@delta;self.P=A@P@A.T+K@R@K.T;self.P=(self.P+self.P.T)/2
        self.t=t;self.last_seen=t;self.accepted+=1
        return True,{'reason':'updated','innovation_squared':score}
    def landing(self,t,plane_z,free_flight=False):
        s=self.state(t)
        if s is None or not s['valid'] or not free_flight:return None
        p,v=s['position'],s['velocity'];disc=v[2]**2+2*9.81*(p[2]-plane_z)
        if disc<0:return None
        dt=(v[2]+np.sqrt(disc))/9.81
        if not 0<dt<=.6:return None
        return {'time_to_plane_s':float(dt),'position_m':p+v*dt+[0,0,-.5*9.81*dt**2],
                'assumption':'estimated slack-rope short ballistic flight; diagnostic only'}
