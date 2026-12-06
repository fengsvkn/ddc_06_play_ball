"""Matching virtual-pose IK and Ruckig; returns URDF references only."""
import numpy as np
from ruckig import Ruckig,InputParameter,Trajectory,Result,RuckigError
from .contracts import vector

class ReferencePlanner:
    def __init__(self,kin,control):
        self.kin=kin;self.c=control;self.limits=np.asarray(control['target_limits_rad'])
        self.otg=Ruckig(6,control['physics_dt_s']);self.reset()
    def reset(self):
        self.q=np.asarray(self.c['home_rad'],float);self.v=np.zeros(6);self.a=np.zeros(6)
        self.ik_goal=self.q.copy();self.start=self.kin.forward(self.q)[0];self.command=self.start.copy()
        self.time=0.;self.valid_trajectory=None;self.trajectory_clock=0.;self.fallback_count=0
    def step(self,action):
        action=np.clip(vector(action,3,'Cartesian policy action'),-1,1)
        if self.time>=self.c['horizon_s']-1e-8:raise RuntimeError('Trial horizon reached')
        candidate_command=np.clip(self.command+self.c['cartesian_increment_m']*action,
                                  self.start+self.c['workspace_lo_m'],self.start+self.c['workspace_hi_m'])
        desired=self.ik_goal.copy();weight=self.c['orientation_weight']
        for _ in range(self.c['ik_iterations']):
            cup,R,J=self.kin.forward(desired)
            rotation_error=.5*sum(np.cross(R[:,i],np.eye(3)[:,i]) for i in range(3))
            error=np.r_[candidate_command-cup,rotation_error*weight]
            if np.linalg.norm(error)<.0001:break
            J=np.vstack([J[:3],J[3:]*weight])
            dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*self.c['ik_damping'],error)
            desired=np.clip(desired+np.clip(dq,-self.c['ik_step_clip_rad'],self.c['ik_step_clip_rad']),self.limits[:,0],self.limits[:,1])
        decimals=self.c.get('solver_input_decimals')
        if decimals is not None:
            if type(decimals) is not int or not 8<=decimals<=12:raise ValueError('Invalid solver input precision')
            # Canonical inputs prevent sub-nanoradian platform differences from
            # selecting different synchronized Ruckig branches in later ticks.
            # This is an independently validated planner profile, not the old
            # simulator's bit-for-bit trajectory. No motor gain/range changes.
            desired=np.round(desired,decimals)
            self.q=np.round(self.q,decimals);self.v=np.round(self.v,decimals);self.a=np.round(self.a,decimals)
        inp=InputParameter(6);inp.current_position=self.q.tolist();inp.current_velocity=self.v.tolist();inp.current_acceleration=self.a.tolist()
        inp.target_position=desired.tolist();inp.target_velocity=[0.]*6;inp.target_acceleration=[0.]*6
        inp.max_velocity=self.c['max_velocity_rad_s'];inp.max_acceleration=self.c['max_acceleration_rad_s2'];inp.max_jerk=self.c['max_jerk_rad_s3']
        candidate=Trajectory(6);fallback=False
        try:
            result=self.otg.calculate(inp,candidate)
            if result not in (Result.Working,Result.Finished):raise RuntimeError(f'Ruckig result {result}')
        except RuckigError:
            if self.valid_trajectory is None:raise
            self.fallback_count+=1;fallback=True
        else:
            self.valid_trajectory=candidate;self.trajectory_clock=0.
        samples=[];dt=self.c['policy_dt_s'];offset=self.c['packet_sample_offset_s']
        for local_t in np.arange(offset,dt,self.c['reference_dt_s']):
            q,v,a=self.valid_trajectory.at_time(self.trajectory_clock+local_t)
            samples.append({'t_offset_s':float(local_t),'t_trial_s':float(self.time+local_t),
                            'q_rad':q,'dq_rad_s':v,'ddq_rad_s2':a})
        # Preserve original simulator's 40 additions, including boundary rounding.
        # Ruckig can choose a different synchronized branch near zero motion when
        # current q/v/a differ even at floating point precision.
        for _ in range(round(dt/self.c['physics_dt_s'])):
            self.trajectory_clock+=self.c['physics_dt_s']
        self.q,self.v,self.a=[np.asarray(x) for x in self.valid_trajectory.at_time(self.trajectory_clock)]
        self.command=candidate_command;self.ik_goal=desired;self.time+=dt
        residual=float(np.linalg.norm(self.kin.forward(desired)[0]-self.command))
        return {'cartesian_target_m':self.command.copy(),'ik_goal_rad':desired,'ik_position_residual_m':residual,
                'references':samples,'reference_end_q_rad':self.q.copy(),'fallback':fallback,
                'frame':'URDF joint1..6 radians; training world base z=0.2m',
                'actuation':False,'can7':'untouched'}
