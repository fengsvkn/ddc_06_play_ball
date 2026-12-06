"""Linux SocketCAN register-80 query only. Never enable/command any motor."""
import socket,struct,time
import numpy as np
from ..contracts import Encoders

class ReadOnlyCAN:
    def __init__(self,interface,signs,timeout=.008):
        if not hasattr(socket,'AF_CAN'):raise RuntimeError('SocketCAN reader requires board Linux')
        self.socket=socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
        self.socket.bind((interface,));self.timeout=timeout;self.signs=np.asarray(signs)
        self.previous=None;self.velocity=np.zeros(6)
    def close(self):self.socket.close()
    def read_angle(self,motor_id):
        # Verified DM register query; no enable, MIT command, or CAN7 write.
        payload=bytes([motor_id,0,0x33,80,0,0,0,0])
        self.socket.send(struct.pack('=IB3x8s',0x7ff,8,payload))
        deadline=time.monotonic()+self.timeout
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError(f'CAN{motor_id} encoder timeout')
            self.socket.settimeout(remaining)
            frame=self.socket.recv(16);can_id,length,data=struct.unpack('=IB3x8s',frame)
            if can_id!=0x10+motor_id or length!=8 or data[:4]!=payload[:4]:continue
            value=struct.unpack('<f',data[4:])[0]
            if not np.isfinite(value):raise ValueError('Invalid CAN encoder value')
            return value
    def read(self):
        begin=time.monotonic();q=np.array([self.read_angle(i) for i in range(1,7)])*self.signs
        end=time.monotonic();t=(begin+end)/2
        if self.previous is not None:
            dt=t-self.previous[0]
            # Encoder-derived rate, not an unverified velocity register.
            if not 0<dt<.1:raise ValueError('Encoder sampling gap; restart acquisition')
            alpha=1-np.exp(-dt/.03);self.velocity=(1-alpha)*self.velocity+alpha*(q-self.previous[1])/dt
        self.previous=(t,q.copy())
        return Encoders(t,q,self.velocity.copy(),end-begin)
