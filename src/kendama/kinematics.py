import numpy as np
from .config import read_json
from .contracts import vector

def quat_rotation(q):
    w,x,y,z=np.asarray(q,float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def axis_rotation(axis,angle):
    axis=np.asarray(axis,float);axis=axis/np.linalg.norm(axis)
    x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)

class Kinematics:
    def __init__(self,path):self.config=read_json(path)
    def forward(self,q):
        q=vector(q,6,'joint radians');p=np.zeros(3);R=np.eye(3);axes=[];origins=[]
        for body in self.config['chain']:
            p=p+R@np.array(body['pos']);R=R@quat_rotation(body['quat'])
            if 'joint_index' in body:
                local=np.array(body['joint_pos']);origin=p+R@local
                axes.append(R@np.array(body['joint_axis']));origins.append(origin)
                rotation=axis_rotation(body['joint_axis'],q[body['joint_index']])
                p=origin-R@rotation@local;R=R@rotation
        cup=p+R@np.array(self.config['cup_site_pos']);cup_R=R@quat_rotation(self.config['cup_site_quat'])
        J=np.vstack([np.column_stack([np.cross(a,cup-o) for a,o in zip(axes,origins)]),np.column_stack(axes)])
        return cup,cup_R,J

    def anchor(self,q,dq,offset):
        cup,R,J=self.forward(q);anchor=cup+R@np.asarray(offset)
        velocity=J[:3]@dq+np.cross(J[3:]@dq,anchor-cup)
        return anchor,velocity,cup

class MuJoCoKinematics(Kinematics):
    """Original numerical kernel, robot-only XML. Never calls mj_step/render."""
    def __init__(self,path):
        import mujoco
        self.mj=mujoco;self.model=mujoco.MjModel.from_xml_path(str(path));self.data=mujoco.MjData(self.model)
        if self.model.nq!=6 or self.model.nv!=6:raise ValueError('Robot-only six-joint kinematic model required')
        self.site=self.model.site('cup_target').id;self.jp=np.zeros((3,6));self.jr=np.zeros((3,6))
    def forward(self,q):
        self.data.qpos[:]=vector(q,6,'joint radians')
        self.mj.mj_kinematics(self.model,self.data);self.mj.mj_comPos(self.model,self.data)
        self.mj.mj_jacSite(self.model,self.data,self.jp,self.jr,self.site)
        # Match advanced-index column layout used in the original IK solver.
        indices=np.arange(6)
        return self.data.site_xpos[self.site].copy(),self.data.site_xmat[self.site].reshape(3,3).copy(),np.vstack([self.jp[:,indices],self.jr[:,indices]])

def make_kinematics(project):
    backend=project.runtime.get('kinematics_backend','numpy')
    if backend=='mujoco_kinematics_only':return MuJoCoKinematics(project.path(project.runtime['kinematics_xml']))
    if backend=='numpy':return Kinematics(project.path(project.runtime['kinematics']))
    raise ValueError('Unsupported kinematic backend')
