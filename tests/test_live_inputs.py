import numpy as np
from kendama.contracts import Encoders
from kendama.pipeline import InferencePipeline
from kendama.ports.live_inputs import LiveInputs

def test_capture_waits_for_encoder_bracket(project):
    pipe=InferencePipeline(project);source=LiveInputs(project)
    home=np.array(project.control['home_rad']);zero=np.zeros(6)
    packet={'frame_id':'1','frame_time':10.01,'width':640,'height':480,'coordinates':'raw_original_pixels','detections':[]}
    source.encoders.append(Encoders(10,home,zero));source.packets.append(packet)
    processed,errors=source.drain(pipe,10.015)
    assert not processed and not errors and len(source.pending)==1
    source.encoders.append(Encoders(10.02,home,zero))
    processed,errors=source.drain(pipe,10.025)
    assert len(processed)==1 and not errors and not source.pending
    assert pipe.tracker.last_frame==10.01
