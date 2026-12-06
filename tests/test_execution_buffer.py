import importlib.util
from pathlib import Path
import numpy as np
import pytest
from kendama.robot import policy_references,policy_transport_delay

spec=importlib.util.spec_from_file_location('buffer_sdk',Path(__file__).parents[1]/'board/sdk_bridge.py')
sdk=importlib.util.module_from_spec(spec);spec.loader.exec_module(sdk)

def plan():
    return {'references':[{'t_offset_s':t,'q_rad':[0]*6,'dq_rad_s':[0]*6}
                          for t in [.0005,.0055,.0105,.0155]]}

def test_measured_late_command_fits_buffer_without_relaxing_consumer():
    # Actual failing cycle: 12.619 ms computation plus 4.438 ms IPC/consumer.
    arrived=10+.012619+.004438
    limits=[[-3,3]]*6
    with pytest.raises(ValueError,match='late'):
        sdk.CommandQueue(limits).offer({'sequence':0,'references':policy_references(plan(),10,.005)},arrived)
    q=sdk.CommandQueue(limits)
    q.offer({'sequence':0,'references':policy_references(plan(),10,.03)},arrived)
    assert q.due(arrived) is None
    assert q.due(10.031) is not None

def test_buffer_preserves_reference_values_and_200hz_cadence():
    old=policy_references(plan(),10,.005);new=policy_references(plan(),10,.03)
    next_block=policy_references(plan(),10.02,.03)
    assert np.allclose([r['deadline'] for r in new],np.array([r['deadline'] for r in old])+.025)
    assert np.allclose(np.diff([r['deadline'] for r in new+next_block]),.005)
    assert [r['q_rad'] for r in old]==[r['q_rad'] for r in new]
    assert [r['dq_rad_s'] for r in old]==[r['dq_rad_s'] for r in new]

def test_legacy_delay_and_invalid_configuration():
    assert policy_transport_delay({}, {'command_delay_s':.005})==.005
    assert policy_transport_delay({'policy_transport_delay_s':.03},{'command_delay_s':.005})==.03
    for value in [-1,.11,float('nan')]:
        with pytest.raises(ValueError):policy_transport_delay({'policy_transport_delay_s':value},{'command_delay_s':.005})
