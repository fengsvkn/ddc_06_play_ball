import threading,pytest
from kendama.async_log import AsyncTextLog

class BlockedDisk:
    def __init__(self):self.started=threading.Event();self.release=threading.Event();self.saved=[]
    def write(self,x):self.started.set();assert self.release.wait(2);self.saved.append(x)
    def flush(self):pass
    def close(self):pass

def test_slow_disk_does_not_block_producer_and_all_records_are_preserved(tmp_path):
    disk=BlockedDisk();log=AsyncTextLog(tmp_path/'events',stream=disk)
    log.write('0\n');assert disk.started.wait(1)
    for i in range(1,200):log.write(str(i)+'\n')
    log.flush();assert not disk.saved
    disk.release.set();log.close()
    assert disk.saved==[str(i)+'\n' for i in range(200)]
    assert log.count==200

def test_writer_backlog_reports_failure_instead_of_blocking_or_silently_dropping(tmp_path):
    disk=BlockedDisk();log=AsyncTextLog(tmp_path/'events',capacity=1,stream=disk)
    log.write('a');assert disk.started.wait(1);log.write('b')
    with pytest.raises(RuntimeError,match='backlog'):log.write('c')
    disk.release.set();log.close();assert disk.saved==['a','b']

def test_background_io_failure_is_reported(tmp_path):
    class BadDisk(BlockedDisk):
        def write(self,x):self.started.set();raise OSError('disk failed')
    disk=BadDisk();log=AsyncTextLog(tmp_path/'events',stream=disk);log.write('a')
    log.thread.join(1)
    with pytest.raises(RuntimeError,match='failed'):log.write('b')
    with pytest.raises(RuntimeError,match='failed'):log.close()
