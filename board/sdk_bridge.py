"""Local IPC to the verified Python 3.10 SDK. Importing this module never enables motors."""
from pathlib import Path
from collections import deque
import argparse,json,math,os,signal,socket,struct,threading,time,hashlib
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kendama.async_log import AsyncTextLog

def bounded_vector(x,lo,hi):
    x=np.asarray(x,float)
    if x.shape!=(6,) or not np.isfinite(x).all() or np.any(x<lo) or np.any(x>hi):raise ValueError('Invalid six-axis reference')
    return x

class CommandQueue:
    def __init__(self,limits):
        self.limits=np.asarray(limits);self.items=deque();self.last_deadline=-math.inf;self.sequence=-1
    def offer(self,message,now):
        if type(message['sequence']) is not int or message['sequence']<=self.sequence:raise ValueError('Nonincreasing command sequence')
        candidate=[];last=self.last_deadline
        for index,row in enumerate(message['references']):
            t=float(row['deadline'])
            if not math.isfinite(t) or t<=last or t<now-.008 or t>now+.25:
                reason='nonfinite' if not math.isfinite(t) else 'nonincreasing' if t<=last else 'late' if t<now-.008 else 'too_far_ahead'
                raise ValueError(f'Reference deadline invalid: {reason}; sequence={message["sequence"]}; index={index}; deadline={t:.9f}; now={now:.9f}; previous={last:.9f}')
            q=bounded_vector(row['q_rad'],self.limits[:,0],self.limits[:,1])
            v=bounded_vector(row['dq_rad_s'],np.full(6,-8.),np.full(6,8.))
            candidate.append((t,q,v));last=t
        if not candidate or len(self.items)+len(candidate)>100:raise ValueError('Command queue empty/full')
        self.items.extend(candidate);self.last_deadline=last;self.sequence=message['sequence']
    def due(self,now):
        chosen=None
        while self.items and self.items[0][0]<=now:chosen=self.items.popleft()
        return chosen

RESUMABLE_REASONS={'ball_track_stale','trial_finished','RGB ball warmup failed after setup','ball_start_not_settled'}

def resume_from_hold(queue,message,current,phase,fault):
    if phase!='needs_attention_holding' or fault not in RESUMABLE_REASONS:
        raise ValueError('Controller fault requires operator attention; cannot resume')
    expected=bounded_vector(message['held_q_rad'],queue.limits[:,0],queue.limits[:,1])
    if np.max(abs(expected-current))>.035:raise ValueError('Resume pose differs from held reference')
    queue.items.clear();queue.last_deadline=-math.inf

def can7_startup_target(current,target):
    if not math.isfinite(current) or not math.isfinite(target) or abs(current-target)>.06:
        raise RuntimeError('CAN7 installation differs by more than startup return range')
    return float(target)

class MotorFeedback:
    """Observe actual STATE packets independently of the native SDK."""
    def __init__(self,interface):
        self.socket=socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW);self.socket.bind((interface,));self.socket.settimeout(.02)
        self.stop=threading.Event();self.lock=threading.Lock();self.age=np.zeros(7);self.states=np.zeros(7,int)
        self.thread=threading.Thread(target=self.receive,daemon=True);self.thread.start()
    def receive(self):
        while not self.stop.is_set():
            try:raw=self.socket.recv(16)
            except socket.timeout:continue
            cid,n,b=struct.unpack('=IB3x8s',raw);i=cid-0x11
            if not 0<=i<7 or n!=8 or b[:3]==bytes([i+1,0,0x33]) or b[0]&15!=i+1:continue
            with self.lock:self.states[i]=b[0]>>4;self.age[i]=time.monotonic()
    def check(self):
        with self.lock:age=self.age.copy();states=self.states.copy()
        if np.max(time.monotonic()-age)>.12:raise RuntimeError('Actual motor STATE feedback stale')
        if np.any(states!=1):raise RuntimeError('Actual motor fault/disabled state '+str(states.tolist()))
    def close(self):
        self.stop.set();self.thread.join(timeout=.1);self.socket.close()

def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--socket',required=True)
    p.add_argument('--out',required=True);p.add_argument('--actuate',action='store_true');p.add_argument('--check-only',action='store_true')
    p.add_argument('--persistent',action='store_true',help='Keep dry IPC consumer alive across producer reconnects')
    args=p.parse_args();c=json.loads(Path(args.config).read_text());out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    import startouchclass
    arm=None;hold7=None;server=None;client=None;feedback=None;stop=threading.Event()
    signal.signal(signal.SIGINT,lambda *a:stop.set());signal.signal(signal.SIGTERM,lambda *a:stop.set())
    current=np.zeros(6);velocity=np.zeros(6);last_command=-math.inf;phase='waiting';fault=None;queue=None
    def status(**extra):
        state=dict(pid=os.getpid(),actuation=args.actuate,phase=phase,error=fault,time=time.monotonic(),
                   config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                   last_sequence=None if queue is None else queue.sequence,**extra)
        tmp=out/'status.tmp';tmp.write_text(json.dumps(state));tmp.replace(out/'status.json');print(json.dumps(state),flush=True)
    os.chdir(c['sdk_workdir'])
    if hashlib.sha256(Path(c['native_library']).read_bytes()).hexdigest()!=c['native_sha256']:raise RuntimeError('SDK library changed')
    if args.check_only:
        arm=startouchclass.SingleArm(can_interface_=c['can_interface'],gripper=False,enable_fd_=False,dry_run=True)
        arm.set_joint_raw([0,.85,-1.55,.7,0,0],[0]*6);arm.cleanup()
        status(sdk_dry_run_pass=True,can7='untouched');return
    path=Path(args.socket)
    if path.exists():raise RuntimeError('IPC socket already exists; do not take over an existing owner')
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(path));os.chmod(path,0o600);server.listen(1);server.settimeout(.1)
    locks=[]
    if args.actuate:
        for name in ['/tmp/kendama-response-20261205/owner.lock',c['owner_lock']]:
            Path(name).parent.mkdir(parents=True,exist_ok=True);lock=Path(name).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
        from calibration_common import MotorReader,assert_idle
        from raw_motor7_hold import RawMotor7Hold,mit_position_packet
        assert_idle();reader=MotorReader()
        try:
            current=np.asarray(reader.joints()['q_urdf_rad']);raw7=reader.read(7,80);limits=[]
            for i in range(1,8):
                if reader.read(i,10)!=1:raise RuntimeError('All motors must already be MIT; no automatic mode changes')
                limits.append([reader.read(i,r) for r in [21,22,23]])
        finally:reader.close()
        expected=np.column_stack([c['device_pmax'],c['device_vmax'],c['device_tmax']])
        if not np.allclose(np.asarray(limits)[:6],expected,rtol=0,atol=1e-6):raise RuntimeError('Device encoding ranges changed')
        fixed7=can7_startup_target(raw7,c['can7_fixed_rad'])
        bounded_vector(current,np.array(c['joint_limits'])[:,0]-.01,np.array(c['joint_limits'])[:,1]+.01)
        sock=socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW);sock.bind((c['can_interface'],))
        try:
            for i in range(6):
                b=mit_position_packet(current[i]*c['signs'][i],*limits[i],kp=c['kp'][i],kd=c['kd'][i])
                sock.send(struct.pack('=IB3x8s',i+1,8,b))
        finally:sock.close()
        # CAN7 register checks and independent receiver precede six-axis enable.
        hold7=RawMotor7Hold(c['can_interface'],angle=raw7,tolerance=.015)
        hold7.packet=mit_position_packet(hold7.target,hold7.pmax,hold7.vmax,hold7.tmax,kp=20.,kd=1.5)
        feedback=MotorFeedback(c['can_interface'])
        try:
            arm=startouchclass.SingleArm(can_interface_=c['can_interface'],gripper=False,enable_fd_=False)
            hold7.start();time.sleep(.2);feedback.check()
            loaded=[line for line in Path('/proc/self/maps').read_text().splitlines() if 'libstartouch.so' in line]
            if not loaded or not all(str(Path(c['native_library'])) in line for line in loaded):raise RuntimeError('Wrong SDK loaded library')
            if abs(raw7-fixed7)>.002:
                alignment={'can7_startup_return':{'from_rad':raw7,'to_rad':fixed7,'duration_s':2.}}
                (out/'startup_alignment.json').write_text(json.dumps(alignment));print(json.dumps(alignment),flush=True)
                begin7=time.monotonic();tick7=begin7
                while True:
                    u=min(1.,(time.monotonic()-begin7)/2.)
                    hold7.target=raw7+(fixed7-raw7)*(3*u*u-2*u*u*u)
                    hold7.packet=mit_position_packet(hold7.target,hold7.pmax,hold7.vmax,hold7.tmax,kp=20.,kd=1.5)
                    feedback.check();hold7.tick();arm.set_joint_raw(current.tolist(),[0]*6)
                    if u>=1:break
                    tick7+=.005;time.sleep(max(0,tick7-time.monotonic()))
            hold7.target=fixed7
            hold7.packet=mit_position_packet(fixed7,hold7.pmax,hold7.vmax,hold7.tmax,kp=20.,kd=1.5)
            if abs(getattr(hold7,'measured_angle',raw7)-fixed7)>.015:raise RuntimeError('CAN7 did not reach fixed angle')
        except BaseException:
            if arm:arm.cleanup()
            hold7.close();feedback.close();server.close();path.unlink();raise
        current=np.asarray(arm.get_joint_positions());phase='holding'
    else:phase='dry_transport'
    queue=CommandQueue(c['joint_limits']);guard=threading.Lock();incoming=deque();closed=threading.Event();first=threading.Event()
    status(q=current.tolist(),can7='fixed' if args.actuate else 'untouched',capabilities=['resume_from_hold','producer_reconnect'])
    try:
        while not stop.is_set():
            try:client,_=server.accept();break
            except socket.timeout:continue
            if args.actuate and arm:arm.set_joint_raw(current.tolist(),[0]*6);hold7.tick()
        if client is None:return
        def receive():
            try:
                with client.makefile('r',encoding='utf-8') as stream:
                    for line in stream:
                        if len(line)>65536:raise ValueError('IPC message too large')
                        message=json.loads(line)
                        with guard:
                            if len(incoming)>30:raise ValueError('IPC backlog')
                            incoming.append(message)
            except Exception as exc:
                with guard:incoming.append({'abort':str(exc)})
            finally:closed.set()
        thread=threading.Thread(target=receive,daemon=True);thread.start();next_tick=time.monotonic();brake=None
        with AsyncTextLog(out/'commands.jsonl') as log:
            while True:
                now=time.monotonic()
                if closed.is_set() and phase=='needs_attention_holding' and (args.actuate or args.persistent):
                    server.settimeout(.001)
                    try:new_client,_=server.accept()
                    except socket.timeout:pass
                    else:
                        thread.join(timeout=.1);client.close();client=new_client;closed.clear()
                        thread=threading.Thread(target=receive,daemon=True);thread.start()
                        status(q=current.tolist(),can7='fixed' if args.actuate else 'untouched',capabilities=['resume_from_hold','producer_reconnect'])
                with guard:messages=list(incoming);incoming.clear()
                for message in messages:
                    if 'release_supported' in message:
                        if phase=='needs_attention_holding':(out/'release_supported').touch()
                        continue
                    if 'resume_from_hold' in message:
                        try:
                            if closed.is_set():raise ValueError('Producer already disconnected; cannot resume')
                            if args.actuate:feedback.check();hold7.tick()
                            resume_from_hold(queue,message,current,phase,fault)
                            fault=None;brake=None;velocity[:]=0;first.clear();last_command=-math.inf;phase='holding'
                            status(q=current.tolist(),can7='fixed' if args.actuate else 'untouched',capabilities=['resume_from_hold','producer_reconnect'])
                        except (KeyError,ValueError,RuntimeError) as exc:fault=str(exc)
                        continue
                    if 'abort' in message:fault=fault or message['abort']
                    else:
                        try:queue.offer(message,now);first.set();last_command=now
                        except (KeyError,ValueError) as exc:fault=str(exc)
                if stop.is_set():fault=fault or 'stop_requested'
                if first.is_set() and (closed.is_set() or now-last_command>.06):fault=fault or 'reference_producer_stale'
                if fault and brake is None and phase!='needs_attention_holding':
                    queue.items.clear();brake=(now,current.copy(),velocity.copy());phase='braking';status()
                if brake is not None:
                    t=min(.3,now-brake[0]);u=t/.3
                    current=brake[1]+brake[2]*.3*(u-u*u+u**3/3)
                    velocity=brake[2]*(1-u)**2
                    if t>=.3:brake=None;velocity[:]=0;phase='needs_attention_holding';status(q=current.tolist(),can7='fixed' if args.actuate else 'untouched',capabilities=['resume_from_hold','producer_reconnect'])
                elif phase!='needs_attention_holding':
                    due=queue.due(now)
                    if due:
                        _,current,velocity=due
                        phase='running' if args.actuate else 'dry_transport'
                bounded_vector(current,np.array(c['joint_limits'])[:,0],np.array(c['joint_limits'])[:,1])
                if args.actuate:
                    feedback.check();hold7.tick();arm.set_joint_raw(current.tolist(),velocity.tolist())
                if log.error is not None:fault=fault or 'command_log_writer_failed'
                else:
                    try:log.write(json.dumps({'t':now,'q':current.tolist(),'dq':velocity.tolist(),'actuation':args.actuate,'phase':phase})+'\n')
                    except RuntimeError:fault=fault or 'command_log_writer_failed'
                if not args.actuate and not args.persistent and closed.is_set() and (not queue.items or fault):break
                if stop.is_set() and phase=='needs_attention_holding':
                    # A signal brakes but does not automatically drop an elevated arm.
                    stop.clear()
                if (out/'release_supported').exists() and phase=='needs_attention_holding':break
                next_tick+=.005
                if now-next_tick>.02:
                    if np.max(abs(velocity))>1e-4 or any(np.max(abs(ref[2]))>1e-4 for ref in queue.items):
                        fault=fault or 'consumer_schedule_gap'
                    next_tick=now
                time.sleep(max(0,next_tick-time.monotonic()))
    finally:
        if arm:arm.cleanup()
        if hold7:hold7.close()
        if feedback:feedback.close()
        if client:client.close()
        if server:server.close()
        if path.exists():path.unlink()
        phase='stopped';status()

if __name__=='__main__':main()
