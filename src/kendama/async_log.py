"""Ordered, bounded file writer; disk flushing never runs in the control loop."""
import queue,threading,time
from pathlib import Path

class AsyncTextLog:
    def __init__(self,path,capacity=2048,stream=None):
        self.queue=queue.Queue(capacity);self.error=None;self.closed=False
        self.path=Path(path);self.stream=stream;self.count=0
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()
    def _run(self):
        try:
            out=self.stream or self.path.open('w',encoding='utf-8')
            try:
                last=time.monotonic()
                while True:
                    item=self.queue.get()
                    if item is None:break
                    out.write(item);self.count+=1
                    if time.monotonic()-last>.5:out.flush();last=time.monotonic()
                out.flush()
            finally:out.close()
        except Exception as e:self.error=e
    def write(self,text):
        if self.closed:raise RuntimeError('Log already closed')
        if self.error:raise RuntimeError('Background log writer failed') from self.error
        try:self.queue.put_nowait(text)
        except queue.Full:raise RuntimeError('Background log backlog exceeded')
    def flush(self):
        # Producer-side flush checks health; the writer flushes at most every .5s.
        if self.error:raise RuntimeError('Background log writer failed') from self.error
    def close(self):
        if self.closed:return
        self.closed=True
        if self.thread.is_alive():
            self.queue.put(None,timeout=10);self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError('Background log did not close')
        if self.error:raise RuntimeError('Background log writer failed') from self.error
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
