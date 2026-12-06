from pathlib import Path
import importlib.util
import numpy as np
import pytest
from kendama.robot import slow_path

spec=importlib.util.spec_from_file_location('sdk_bridge',Path(__file__).resolve().parents[1]/'board/sdk_bridge.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_transport_rejects_duplicate_late_and_out_of_bounds():
    queue=module.CommandQueue([[-2,2]]*6)
    def message(sequence,t,q=0):return {'sequence':sequence,'references':[{'deadline':t,'q_rad':[q]*6,'dq_rad_s':[0]*6}]}
    queue.offer(message(0,10.01),10)
    with pytest.raises(ValueError):queue.offer(message(0,10.02),10)
    with pytest.raises(ValueError):queue.offer(message(1,9.9),10)
    with pytest.raises(ValueError):queue.offer(message(1,10.02,3),10)
    assert queue.due(10) is None
    assert queue.due(10.02)[0]==10.01
    assert queue.due(10.03) is None

def test_slow_setup_preserves_limits_and_zero_end_velocity(project):
    origin=np.array([-.174,-.204,-.005,.522,.169,.024]);target=np.array(project.control['home_rad'])
    path=slow_path(origin,target,project.control)
    assert path.duration>4
    samples=[path.at_time(t) for t in np.linspace(0,path.duration,1000)]
    assert np.max(abs(np.array([x[1] for x in samples])))<=.30000001
    np.testing.assert_allclose(samples[-1][0],target,atol=1e-9)
    np.testing.assert_allclose(samples[-1][1],[0]*6,atol=1e-9)

@pytest.mark.parametrize('deadline,reason',[(9.98,'late'),(10.5,'too_far_ahead'),(float('nan'),'nonfinite')])
def test_deadline_error_identifies_rejected_command(deadline,reason):
    queue=module.CommandQueue([[-2,2]]*6)
    with pytest.raises(ValueError,match=reason+'; sequence=4; index=0'):
        queue.offer({'sequence':4,'references':[{'deadline':deadline,'q_rad':[0]*6,'dq_rad_s':[0]*6}]},10)
    assert queue.sequence==-1 and not queue.items
