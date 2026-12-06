from pathlib import Path
import json, hashlib
import numpy as np

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

class Project:
    def __init__(self,root,config='configs/runtime.json'):
        self.root=Path(root).resolve()
        self.runtime=read_json(self.path(config))
        if self.runtime['mode']!='shadow' or self.runtime['clock']!='same_host_monotonic_s':
            raise ValueError('Only shadow mode with same-host monotonic time is supported')
        self.control=read_json(self.path(self.runtime['control']))
        self.hardware=read_json(self.path(self.runtime['hardware_profile']))
        self.identities=read_json(self.root/'models/identities.json')
        self.verify_models()
        c=self.control
        for key in ['home_rad','max_velocity_rad_s','max_acceleration_rad_s2','max_jerk_rad_s3']:
            a=np.asarray(c[key],float)
            if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError(f'Invalid {key}')
        if any(np.any(np.asarray(c[k])<=0) for k in ['max_velocity_rad_s','max_acceleration_rad_s2','max_jerk_rad_s3']):
            raise ValueError('Positive reference limits required')
        if not np.isclose(c['policy_dt_s'],.02) or not np.isclose(c['cartesian_increment_m'],.04):
            raise ValueError('Existing ONNX requires 50 Hz / 0.04m Cartesian increments')

    def path(self,name):
        path=(self.root/name).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Resource must remain within project')
        return path

    def verify_models(self):
        for name,identity in self.identities['assets'].items():
            file=self.path(name)
            if file.stat().st_size!=identity['bytes'] or hashlib.sha256(file.read_bytes()).hexdigest()!=identity['sha256']:
                raise ValueError(f'Model identity mismatch: {name}')
