"""Continuous DM STATE reception. Idle requests refresh state, never enable motors.

Kernel receive timestamps keep socket backlog from becoming fresh measurements.
q comes from 16-bit device feedback; dq retains the prior 30-ms differentiated
position filter. Device velocity is decoded for diagnostics only.
"""
import socket
import struct
import threading
import time
import numpy as np
from ..contracts import Encoders


def decode_state(can_id, length, data, pmax, vmax):
    i = can_id - 0x11
    if not 0 <= i < 6 or length != 8 or len(data) != 8:
        return None
    # Register responses share feedback CAN IDs but are not STATE samples.
    if data[:3] == bytes([i + 1, 0, 0x33]) or data[0] & 15 != i + 1:
        return None
    q_bits = (data[1] << 8) | data[2]
    v_bits = (data[3] << 4) | (data[4] >> 4)
    q = q_bits * (2 * pmax[i] / 65535) - pmax[i]
    v = v_bits * (2 * vmax[i] / 4095) - vmax[i]
    return i, q, v, data[0] >> 4


def complete_sample(times, positions, now, max_age=.025, max_span=.025):
    times = np.asarray(times)
    if np.any(times <= 0) or np.any(now - times < 0) or np.max(now - times) > max_age:
        raise TimeoutError('No complete fresh six-axis STATE feedback')
    span = float(np.max(times) - np.min(times))
    if span > max_span:
        raise ValueError('STATE feedback acquisition span exceeds timing contract')
    return float((np.min(times) + np.max(times)) / 2), np.asarray(positions).copy(), span


class FeedbackCAN:
    def __init__(self, interface, hardware, timeout=.008):
        if not hasattr(socket, 'AF_CAN'):
            raise RuntimeError('SocketCAN reader requires board Linux')
        self.signs = np.asarray(hardware['motor_signs'], float)
        self.pmax = np.asarray(hardware['device_pmax_rad'], float)
        self.vmax = np.asarray(hardware['device_vmax_rad_s'], float)
        if any(a.shape != (6,) or not np.isfinite(a).all() for a in (self.signs, self.pmax, self.vmax)):
            raise ValueError('Invalid six-axis feedback configuration')
        if np.any(self.pmax <= 0) or np.any(self.vmax <= 0):
            raise ValueError('Invalid device feedback ranges')
        self.socket = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            # CAN_ERR_FLAG in a filter mask routes to the kernel's error list.
            # Exact standard data-frame filters mask EFF/RTR only.
            filters = b''.join(struct.pack('=II', 0x11 + i, 0xc00007ff) for i in range(6))
            self.socket.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
            # Linux SO_TIMESTAMPNS (64-bit S600 timespec).
            self.timestamp_option = getattr(socket, 'SO_TIMESTAMPNS', 35)
            self.socket.setsockopt(socket.SOL_SOCKET, self.timestamp_option, 1)
            self.socket.bind((interface,))
            self.socket.settimeout(.02)
        except BaseException:
            self.socket.close()
            raise
        self.timeout = timeout
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.times = np.zeros(6)
        self.positions = np.zeros(6)
        self.device_velocity = np.zeros(6)
        self.states = np.zeros(6, int)
        self.previous = None
        self.velocity = np.zeros(6)
        self.last_refresh = -float('inf')
        self.error = None
        self.counts = {'state_packets': 0, 'refresh_batches': 0, 'ignored_frames': 0}
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        try:
            while not self.stop.is_set():
                try:
                    raw, ancillary, flags, _ = self.socket.recvmsg(16, socket.CMSG_SPACE(16))
                except socket.timeout:
                    continue
                cid, length, data = struct.unpack('=IB3x8s', raw)
                decoded = decode_state(cid, length, data, self.pmax, self.vmax)
                if decoded is None:
                    with self.condition:
                        self.counts['ignored_frames'] += 1
                    continue
                stamp = None
                for level, kind, value in ancillary:
                    if level == socket.SOL_SOCKET and kind == self.timestamp_option:
                        sec, ns = struct.unpack('=qq', value[:16])
                        stamp = sec + ns * 1e-9 + (time.monotonic() - time.time())
                if stamp is None or flags & socket.MSG_CTRUNC:
                    raise RuntimeError('Kernel CAN receive timestamp unavailable')
                i, q, v, state = decoded
                with self.condition:
                    if stamp > self.times[i]:
                        self.times[i] = stamp
                        self.positions[i] = q * self.signs[i]
                        self.device_velocity[i] = v * self.signs[i]
                        self.states[i] = state
                        self.counts['state_packets'] += 1
                        self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = str(error)
                self.condition.notify_all()

    def diagnostic(self):
        with self.condition:
            return dict(source='dm_state_kernel_timestamp', **self.counts,
                        age_ms=((time.monotonic() - self.times) * 1000).tolist(),
                        states=self.states.tolist(), device_dq_rad_s=self.device_velocity.tolist(),
                        position_resolution_rad=(2 * self.pmax / 65535).tolist(), error=self.error)

    def read(self):
        deadline = time.monotonic() + self.timeout
        with self.condition:
            now = time.monotonic()
            # With motors enabled, the 200-Hz command stream supplies feedback.
            # Idle STATE refresh is the SDK's [id,0,0xCC,0,...] query on 0x7FF.
            if np.max(now - self.times) > .005 and now - self.last_refresh >= .01:
                for motor_id in range(1, 7):
                    data = bytes([motor_id, 0, 0xcc, 0, 0, 0, 0, 0])
                    self.socket.send(struct.pack('=IB3x8s', 0x7ff, 8, data))
                self.last_refresh = now
                self.counts['refresh_batches'] += 1
            while True:
                if self.error:
                    raise RuntimeError('CAN receiver: ' + self.error)
                try:
                    t, q, span = complete_sample(self.times, self.positions, time.monotonic())
                    if self.previous is None or t > self.previous[0]:
                        break
                except TimeoutError:
                    pass
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('No new complete six-axis STATE sample')
                self.condition.wait(remaining)
            if np.any(self.states > 1):
                raise RuntimeError('Motor STATE fault ' + str(self.states.tolist()))
        if self.previous is not None:
            dt = t - self.previous[0]
            if not 0 < dt < .1:
                raise ValueError('Encoder sampling gap; restart acquisition')
            alpha = 1 - np.exp(-dt / .03)
            self.velocity = (1 - alpha) * self.velocity + alpha * (q - self.previous[1]) / dt
        self.previous = (t, q.copy())
        return Encoders(t, q, self.velocity.copy(), span)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.1)
        self.socket.close()
