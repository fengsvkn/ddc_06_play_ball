"""Independent HTTP and encoder sampling; all timestamps stay on the S600 clock."""
from collections import deque
import threading,time
from .http_yolo import HTTPYolo
from .feedback_can import FeedbackCAN

class LiveInputs:
    def __init__(self,project):
        self.project=project;self.lock=threading.Lock();self.stop=threading.Event()
        self.encoders=deque(maxlen=300);self.packets=deque(maxlen=120);self.errors=deque(maxlen=30)
        self.pending=deque(maxlen=120);self.counts={'encoder_samples':0,'unique_frames':0,'acquisition_errors':0,'unbracketed_dropped':0,'encoder_rejected_samples':0}
        self.threads=[];self.reader=None
    def start(self):
        for fn in [self._encoders,self._frames]:
            t=threading.Thread(target=fn,daemon=True);self.threads.append(t);t.start()
        return self
    def _error(self,error):
        with self.lock:self.errors.append(str(error));self.counts['acquisition_errors']+=1
    def _encoders(self):
        r=self.project.runtime
        try:
            self.reader=FeedbackCAN(r['socketcan_interface'],self.project.hardware)
            while not self.stop.is_set():
                begin=time.monotonic()
                try:
                    sample=self.reader.read()
                    with self.lock:self.encoders.append(sample);self.counts['encoder_samples']+=1
                except (ValueError,RuntimeError,OSError) as error:
                    self.reader.previous=None;self._error(error)
                self.stop.wait(max(0,.01-(time.monotonic()-begin)))
        except (ValueError,RuntimeError,OSError) as error:self._error(error)
        finally:
            if self.reader:self.reader.close()
    def _frames(self):
        r=self.project.runtime;source=HTTPYolo(r['yolo_url'],r['http_timeout_s'],r.get('image_observation_mode','raw'));last=None
        while not self.stop.is_set():
            begin=time.monotonic()
            try:
                packet=source.read()
                if packet['frame_id']!=last:
                    with self.lock:self.packets.append(packet);self.counts['unique_frames']+=1
                    last=packet['frame_id']
            except (ValueError,RuntimeError,OSError) as error:self._error(error)
            self.stop.wait(max(0,r.get('frame_poll_interval_s',.005)-(time.monotonic()-begin)))
    def drain(self,pipe,now):
        with self.lock:
            samples=list(self.encoders);self.encoders.clear()
            self.pending.extend(self.packets);self.packets.clear()
            errors=list(self.errors);self.errors.clear()
        for sample in samples:
            try:pipe.encoders.add(sample)
            except ValueError as error:
                errors.append(str(error))
                with self.lock:self.counts['encoder_rejected_samples']+=1
        processed=[]
        while self.pending and pipe.encoders.samples:
            packet=self.pending[0];t=packet['frame_time']
            if t>pipe.encoders.samples[-1].t:break
            self.pending.popleft()
            if t<pipe.encoders.samples[0].t:
                self.counts['unbracketed_dropped']+=1;continue
            accepted=pipe.observe(packet,now);processed.append((packet,accepted))
        return processed,errors
    def diagnostic(self):
        with self.lock:counts=dict(self.counts)
        return {'counts':counts,'encoder_source':None if self.reader is None else self.reader.diagnostic()}
    def close(self):
        self.stop.set()
        for thread in self.threads:thread.join(timeout=1)
