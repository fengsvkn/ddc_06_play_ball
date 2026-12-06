"""Board-only supervisor: live RGB/encoders -> policy -> local SDK consumer."""
from pathlib import Path
import json,os,socket,subprocess,time,signal
import numpy as np

def sdk_exit_reason(log_path):
    """Include the SDK's last error when startup exits before publishing status."""
    try:
        lines=Path(log_path).read_text(encoding='utf-8',errors='replace').splitlines()
    except OSError:lines=[]
    last=next((line.strip() for line in reversed(lines) if line.strip()),None)
    return 'SDK consumer exited'+(': '+last if last else '; inspect sdk.log')

def ipc_socket_path(owner):
    """Linux AF_UNIX names must fit sun_path even in deeply nested run folders."""
    import hashlib
    owner=Path(owner).resolve()
    legacy=owner/'sdk.sock'
    if legacy.exists():return legacy
    directory=Path('/tmp')/f'kendama-ipc-{os.getuid()}'
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    name=hashlib.sha256(str(owner).encode()).hexdigest()[:24]+'.sock'
    path=directory/name
    (owner/'ipc.json').write_text(json.dumps({'path':str(path),'owner':str(owner)}))
    return path
from ruckig import Ruckig,InputParameter,Trajectory,Result
from .contracts import jsonable
from .pipeline import InferencePipeline
from .ports.live_inputs import LiveInputs

def bridge_environment(config):
    env=os.environ.copy()
    env.update(PYTHONPATH=config['pythonpath'],LD_LIBRARY_PATH=str(Path(config['native_library']).parent),
               STARTOUCH_RAW_MIT_PASSTHROUGH='1',STARTOUCH_RAW_MIT_CAN_HZ='200',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    return env

def policy_transport_delay(runtime,config):
    """Fixed execution buffer, keeping each 20 ms policy block unchanged."""
    delay=float(runtime.get('policy_transport_delay_s',config['command_delay_s']))
    if not np.isfinite(delay) or not 0<=delay<=.1:
        raise ValueError('Invalid policy transport delay')
    return delay

def policy_references(plan,tick,delay):
    return [{'deadline':tick+delay+r['t_offset_s'],
             'q_rad':r['q_rad'],'dq_rad_s':r['dq_rad_s']}
            for r in plan['references']]

def slow_path(origin,target,control):
    inp=InputParameter(6);inp.current_position=list(origin);inp.current_velocity=[0.]*6;inp.current_acceleration=[0.]*6
    inp.target_position=list(target);inp.target_velocity=[0.]*6;inp.target_acceleration=[0.]*6
    inp.max_velocity=[min(.3,x) for x in control['max_velocity_rad_s']]
    inp.max_acceleration=[min(.8,x) for x in control['max_acceleration_rad_s2']]
    inp.max_jerk=[min(4.,x) for x in control['max_jerk_rad_s3']]
    trajectory=Trajectory(6);result=Ruckig(6,.005).calculate(inp,trajectory)
    if result not in (Result.Working,Result.Finished):raise RuntimeError('Initial-pose trajectory failed')
    return trajectory

def robot(project,board_config,out,actuate=False,prepare=False,prepare_only=False):
    if prepare_only and not actuate:raise ValueError('--prepare-only requires --actuate')
    config=json.loads(Path(board_config).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=False)
    pipe=InferencePipeline(project);source=LiveInputs(project).start();bridge=None;client=None;sequence=0
    stopped=False;old_handlers={};last_deadline=-float('inf')
    def interrupt(*unused):
        nonlocal stopped
        stopped=True
    for signum in [signal.SIGINT,signal.SIGTERM]:old_handlers[signum]=signal.signal(signum,interrupt)
    before=time.monotonic();error=None;active=False;actuation_started=False;plans=0;setup_origin=None
    logfile=(out/'inference.jsonl').open('w',encoding='utf-8');consumer_log=(out/'sdk.log').open('w',encoding='utf-8')
    inputlog=(out/'inputs.jsonl').open('w',encoding='utf-8')
    def record(result):
        logfile.write(json.dumps(jsonable(result),allow_nan=False)+'\n');logfile.flush()
    def send(references):
        nonlocal sequence,last_deadline
        client.sendall((json.dumps({'sequence':sequence,'references':references},allow_nan=False)+'\n').encode());sequence+=1
        last_deadline=references[-1]['deadline']
    def collect():
        if stopped:raise RuntimeError('stop_requested')
        if bridge is not None:
            if bridge.poll() is not None:raise RuntimeError(sdk_exit_reason(out/'sdk.log'))
            status_file=out/'consumer/status.json'
            if status_file.exists():
                status=json.loads(status_file.read_text())
                if status.get('phase') in ['braking','needs_attention_holding','stopped']:raise RuntimeError('SDK consumer: '+str(status.get('error')))
        now=time.monotonic();processed,errors=source.drain(pipe,now)
        sample=pipe.encoders.current(now)
        inputlog.write(json.dumps(jsonable({'time':now,**source.diagnostic(),'acquisition_errors':errors,
            'encoder':None if sample is None else {'t':sample.t,'q':sample.q,'dq':sample.dq,'span_s':sample.span_s},
            'observations':[{'packet':packet,'accepted':accepted} for packet,accepted in processed]}),allow_nan=False)+'\n')
        inputlog.flush()
        return now,processed,errors
    try:
        # Collect real inputs before any SDK object can enable motors.
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            now,processed,errors=collect();time.sleep(.02)
        e=pipe.encoders.current(time.monotonic())
        if e is None:raise RuntimeError('No fresh six-axis encoders; no motor enabled')
        setup_origin=e.q.copy();home=np.asarray(project.control['home_rad'])
        record({'stage':'preflight','q':e.q,'tracking':pipe.tracker.diagnostic,'actuation':False})
        if np.max(abs(e.q-home))>project.runtime['trial_start_home_tolerance_rad'] and not (prepare or prepare_only):
            raise RuntimeError('Arm is outside trained home. Use --prepare for one slow coordinated initial move')
        if not actuate:
            if pipe.status!='ready':raise RuntimeError('No valid real ball track; dry transport not started')
            if np.max(abs(e.q-home))>project.runtime['trial_start_home_tolerance_rad']:raise RuntimeError('Dry transport does not move to home')
        elif not (prepare or prepare_only) and not pipe.tracker.diagnostic.get('ball_detection'):
            raise RuntimeError('No associated real ball measurement; no motor enabled')
        ipc=ipc_socket_path(out)
        command=[config['sdk_python'],str(project.root/'board/sdk_bridge.py'),'--config',str(Path(board_config).resolve()),
                 '--socket',str(ipc),'--out',str(out/'consumer')]
        if actuate:command.append('--actuate')
        bridge=subprocess.Popen(command,env=bridge_environment(config),stdout=consumer_log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+10
        while not (out/'consumer/status.json').exists():
            if bridge.poll() is not None:raise RuntimeError(sdk_exit_reason(out/'sdk.log'))
            if time.monotonic()>deadline:raise RuntimeError('SDK consumer startup timed out')
            collect();time.sleep(.02)
        client=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);client.settimeout(.25);client.connect(str(ipc));actuation_started=actuate
        def move(target):
            e=pipe.encoders.current(time.monotonic())
            if e is None:raise RuntimeError('Encoder state unavailable before setup move')
            trajectory=slow_path(e.q,target,project.control);begin=time.monotonic()+.05
            for batch_start in np.arange(0,trajectory.duration+.025,.02):
                while time.monotonic()<begin+batch_start-.02:collect();time.sleep(.002)
                refs=[]
                for dt in [.0005,.0055,.0105,.0155]:
                    t=batch_start+dt;q,v,_=trajectory.at_time(min(t,trajectory.duration))
                    refs.append({'deadline':begin+t,'q_rad':q,'dq_rad_s':v})
                send(refs);record({'stage':'slow_setup','time':time.monotonic(),'references':refs,'actuation':actuate})
            while time.monotonic()<last_deadline+.005:collect();time.sleep(.002)
            end=time.monotonic()+1
            while time.monotonic()<end:
                now,processed,errors=collect();e=pipe.encoders.current(now)
                if e is not None and np.max(abs(e.q-target))<.035 and np.max(abs(e.dq))<.08:return
                send([{'deadline':now+.01,'q_rad':list(target),'dq_rad_s':[0.]*6}]);time.sleep(.02)
            raise RuntimeError('Initial pose not reached')
        if (prepare or prepare_only) and actuate:move(home)
        if prepare_only:
            client.sendall(b'{"abort":"prepare_finished"}\n')
            return
        pipe.reset();deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            now,processed,errors=collect()
            send([{'deadline':now+.01,'q_rad':home.tolist(),'dq_rad_s':[0.]*6}])
            if pipe.status=='ready':break
            time.sleep(.02)
        if pipe.status!='ready':raise RuntimeError('RGB ball warmup failed after setup')
        while time.monotonic()<last_deadline+.005:collect();time.sleep(.002)
        now=time.monotonic();pipe.start_trial(now);active=True;next_tick=now
        while pipe.status=='active':
            if time.monotonic()<next_tick:time.sleep(next_tick-time.monotonic())
            now,processed,errors=collect();result=pipe.tick(now);result.update(time=now,stage='policy',actuation=actuate)
            record(result)
            if 'plan' in result:
                refs=policy_references(result['plan'],next_tick,policy_transport_delay(project.runtime,config))
                send(refs);plans+=1
            next_tick+=.02
        if pipe.status=='requires_reset':raise RuntimeError(pipe.reason)
        # Horizon completion is not a measured catch. Brake/hold, never repeat automatically.
        if client:client.sendall(b'{"abort":"trial_finished"}\n')
    except Exception as exc:
        error=str(exc);record({'error':error,'time':time.monotonic(),'actuation_started':actuation_started})
        if client:
            try:client.sendall((json.dumps({'abort':error})+'\n').encode())
            except OSError:pass
    finally:
        if client:client.close()
        source.close();logfile.close();consumer_log.close();inputlog.close()
        if bridge and bridge.poll() is None and not actuate:
            bridge.wait(timeout=3)
        for signum,handler in old_handlers.items():signal.signal(signum,handler)
        report={'actuation_started':actuation_started,'policy_started':active,'policy_plans':plans,'error':error,
                'elapsed_s':time.monotonic()-before,'consumer_pid':None if bridge is None else bridge.pid,
                'catch_success':None,'prepare_only':prepare_only,'ending':'consumer brakes and holds until supported release' if actuation_started else 'no motors enabled',
                'source_diagnostic':source.diagnostic(),
                'can7':'fixed installation angle' if actuation_started else 'untouched'}
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
    if error:raise RuntimeError(error)
