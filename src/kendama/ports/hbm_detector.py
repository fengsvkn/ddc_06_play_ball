"""Optional S600 single-image BPU port, lazy runtime import."""
import numpy as np
from .yolo_decode import inputs_for_bgr,detect

class HBMDetector:
    def __init__(self,path):
        import hbm_runtime
        self.runtime=hbm_runtime.HB_HBMRuntime(str(path));self.name=self.runtime.model_names[0]
        names=self.runtime.input_names[self.name]
        self.iy=next(x for x in names if x.endswith('_y'));self.iuv=next(x for x in names if x.endswith('_uv'))
        self.keys=['output0','517','525','539','547','555','569','577','585']
    def detect(self,bgr):
        if bgr.shape!=(480,640,3) or bgr.dtype!=np.uint8:raise ValueError('Require original uint8 BGR 640x480')
        y,uv,meta=inputs_for_bgr(bgr)
        outputs=self.runtime.run({self.name:{self.iy:np.ascontiguousarray(y),self.iuv:np.ascontiguousarray(uv)}})[self.name]
        values=[]
        for key,shape in zip(self.keys,[(1,h,h,c) for h in (80,40,20) for c in (2,64,3)]):
            v=np.asarray(outputs[key])
            if v.shape!=shape or v.dtype!=np.float32 or not np.isfinite(v).all():raise RuntimeError('HBM output contract changed: '+key)
            values.append(v)
        return detect(values,meta)
