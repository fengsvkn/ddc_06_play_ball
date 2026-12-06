from pathlib import Path
import importlib.util
import json

import pytest

from kendama.motor7 import current_motor7_hold_type
from kendama.robot import sdk_exit_reason


class VendorHolder:
    """Exercise the vendor's constructor/start callback and packet reset order."""
    def __init__(self, interface):
        self.interface = interface
        self.target = .03344
        self.pmax, self.vmax, self.tmax = 12.5, 30., 10.
        self.encoder = self.start_angle
        self.verify_position()

    def read_parameter(self, rid):
        assert rid == 80
        return self.encoder

    def verify_position(self):
        raise RuntimeError('old fixed-angle comparison must not run')

    def start(self):
        # Deployed holder recaptures, builds a low-gain packet, then verifies.
        self.target = self.read_parameter(80)
        self.packet = 'vendor-default-low-gains'
        self.verify_position()
        self.first_packet_sent = self.packet


def packet(angle, pmax, vmax, tmax, *, kp, kd):
    return (angle, pmax, vmax, tmax, kp, kd)


@pytest.mark.parametrize('angle', [-8., -3.1, -.4, .03344, 3.175, 6.3, 11.])
def test_any_current_position_is_captured_without_return_to_reference(angle):
    holder_type = current_motor7_hold_type(VendorHolder, packet)
    holder_type.start_angle = angle
    holder = holder_type('fake_can')
    holder.start()
    assert holder.target == angle
    assert holder.first_packet_sent == (angle, 12.5, 30., 10., 20., 1.5)


def test_position_changed_before_enable_is_recaptured_without_rejection():
    holder_type = current_motor7_hold_type(VendorHolder, packet)
    holder_type.start_angle = -.5
    holder = holder_type('fake_can')
    holder.encoder = 4.1
    holder.start()
    assert holder.target == 4.1
    assert holder.first_packet_sent[0] == 4.1
    assert holder.first_packet_sent[-2:] == (20., 1.5)


def test_invalid_encoder_cannot_be_encoded_as_a_hold_packet():
    def rejecting_packet(*args, **kwargs):
        raise ValueError('invalid encoder feedback')
    holder_type = current_motor7_hold_type(VendorHolder, rejecting_packet)
    holder_type.start_angle = float('nan')
    with pytest.raises(ValueError, match='invalid encoder feedback'):
        holder_type('fake_can')


def test_reconnect_does_not_compare_can7_to_a_fixed_angle(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'board/start_vision.py'
    spec = importlib.util.spec_from_file_location('launcher_current_hold', script)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setattr(launcher, 'process_alive', lambda pid: True)
    path = tmp_path / 'evidence/run/control/consumer/status.json'
    path.parent.mkdir(parents=True)
    state = {'pid': 123, 'actuation': True, 'phase': 'needs_attention_holding',
             'error': 'trial_finished', 'config_sha256': 'same', 'capabilities': ['producer_reconnect']}
    for angle in (None, -4., 8.):
        state['can7_target_rad'] = angle
        path.write_text(json.dumps(state))
        assert launcher.controller_owner(tmp_path, 'same') == path.parent.parent


def test_sdk_startup_error_is_visible_in_supervisor_message(tmp_path):
    log = tmp_path / 'sdk.log'
    log.write_text('Traceback (most recent call last):\nValueError: specific SDK startup failure\n\n')
    assert sdk_exit_reason(log) == 'SDK consumer exited: ValueError: specific SDK startup failure'
    assert 'inspect sdk.log' in sdk_exit_reason(tmp_path / 'missing.log')
