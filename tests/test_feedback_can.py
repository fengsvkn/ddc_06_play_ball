import numpy as np
import pytest
from kendama.ports.feedback_can import decode_state, complete_sample


def test_state_layout_and_device_ranges():
    # ID3 enabled, position midpoint, velocity word 0xFFF (+10rad/s).
    data = bytes.fromhex('13 80 00 ff f0 00 1e 1d')
    i, q, v, state = decode_state(0x13, 8, data, [12.5]*6, [10]*3+[30]*3)
    assert (i, state) == (2, 1)
    assert q == pytest.approx(12.5/65535)
    assert v == 10
    # Same word on axis4 uses the actual 30rad/s device range.
    assert decode_state(0x14, 8, bytes.fromhex('14 80 00 ff f0 00 1e 1d'), [12.5]*6, [10]*3+[30]*3)[2] == 30


@pytest.mark.parametrize('cid,n,data', [
    (0x17,8,bytes.fromhex('17 80 00 ff f0 00 1e 1d')),
    (0x13,8,bytes.fromhex('03 00 33 50 12 34 56 78')),
    (0x13,8,bytes.fromhex('12 80 00 ff f0 00 1e 1d')),
    (0x13,7,bytes.fromhex('13 80 00 ff f0 00 1e 1d')),
    (0x80000013,8,bytes.fromhex('13 80 00 ff f0 00 1e 1d')),
])
def test_rejects_register_responses_wrong_motor_and_can7(cid,n,data):
    assert decode_state(cid,n,data,[12.5]*6,[10]*3+[30]*3) is None


def test_old_socket_backlog_or_missing_axis_cannot_look_fresh():
    with pytest.raises(TimeoutError):
        complete_sample([10]*6,np.zeros(6),10.06)
    with pytest.raises(TimeoutError):
        complete_sample([10]*5+[0],np.zeros(6),10.01)
    with pytest.raises(TimeoutError):
        complete_sample([10]*5+[10.1],np.zeros(6),10.01)


def test_sample_time_brackets_axis_measurements():
    t,q,span=complete_sample([10,10.001,10.002,10.003,10.004,10.005],np.arange(6),10.006)
    assert t == pytest.approx(10.0025)
    assert span == pytest.approx(.005)
    assert np.array_equal(q,np.arange(6))
