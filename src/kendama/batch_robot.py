"""Several real vision policy episodes, one SDK instance and one motor enable.

This entry cannot take over a running single-trial controller. It is intended
for a supported restart followed by bounded automatic retries.
"""
from pathlib import Path
import json,os,signal,socket,subprocess,time,hashlib
import numpy as np
from .contracts import jsonable
from .pipeline import InferencePipeline
from .ports.live_inputs import LiveInputs
from .async_log import AsyncTextLog
from .robot import bridge_environment,slow_path,ipc_socket_path,policy_transport_delay,policy_references,sdk_exit_reason

def measured_ball_settled(history,now,anchor,rope_length):
    rows=[r for r in history if r.get('valid') and now-.6<=r['t']<=now]
    if len(rows)<12 or now-rows[-1]['t']>.08 or rows[-1]['t']-rows[0]['t']<.45:
        return False,{'reason':'insufficient_fresh_measurement_window','measurements':len(rows)}
    ts=np.array([r['t'] for r in rows]);positions=np.array([r['position_m'] for r in rows]);dt=ts-ts.mean()
    if np.max(np.diff(ts))>.1:return False,{'reason':'measurement_gap'}
    center=np.median(positions,axis=0);velocity=(dt[:,None]*(positions-positions.mean(axis=0))).sum(axis=0)/(dt@dt)
    expected=np.asarray(anchor)+[0,0,-rope_length-.03]
    residual=np.linalg.norm(positions-(positions.mean(axis=0)+dt[:,None]*velocity),axis=1)
    diagnostic={'reason':'measured_window','measurements':len(rows),'speed_m_s':float(np.linalg.norm(velocity)),
                'distance_m':float(np.linalg.norm(center-expected)),'residual_p90_m':float(np.percentile(residual,90))}
    return diagnostic['speed_m_s']<.25 and diagnostic['distance_m']<.06 and diagnostic['residual_p90_m']<.025,diagnostic

def initial_ball_settled(state,anchor,rope_length):
    if state is None or not state['valid']:return False
    expected=np.asarray(anchor)+[0,0,-rope_length-.03]
    return np.linalg.norm(state['position']-expected)<.06 and np.linalg.norm(state['velocity'])<.25

def batch_robot(project,board_config,out,trials=20,actuate=False,attach_control=None):
    if not actuate:raise ValueError('Batch requires explicit --actuate')
    if type(trials)!=int or not 1<=trials<=20:raise ValueError('Batch trial count must be within 1..20')
    config=json.loads(Path(board_config).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=False)
    transport_delay=policy_transport_delay(project.runtime,config)
    owner=Path(attach_control).resolve() if attach_control else out
    (out/'controller_owner.json').write_text(json.dumps({'path':str(owner),'attached':bool(attach_control)}))
    pipe=InferencePipeline(project);source=LiveInputs(project).start();bridge=None;client=None;seq=0;next_deadline=-float('inf');owner_pid=None
    stop=False;active=False;episodes=[];old_handlers={};begin=time.monotonic()
    sdklog=(out/'sdk.log').open('w');inferlog=AsyncTextLog(out/'inference.jsonl');inputlog=AsyncTextLog(out/'inputs.jsonl')
    epilog=None
    episode=None;result=None;plans=0;started=None
    def signal_stop(*unused):
        nonlocal stop
        stop=True
    for signum in [signal.SIGINT,signal.SIGTERM]:old_handlers[signum]=signal.signal(signum,signal_stop)
    def status():
        p=owner/'consumer/status.json'
        if not p.exists():return None
        return json.loads(p.read_text())
    def record(row):
        payload=json.dumps(jsonable(row),allow_nan=False)+'\n'
        inferlog.write(payload);inferlog.flush()
        if epilog is not None:epilog.write(payload)
    def collect():
        if stop:raise RuntimeError('stop_requested')
        if bridge is not None and bridge.poll() is not None:raise RuntimeError(sdk_exit_reason(out/'sdk.log'))
        if owner_pid is not None:os.kill(owner_pid,0)
        now=time.monotonic();processed,errors=source.drain(pipe,now);e=pipe.encoders.current(now)
        inputlog.write(json.dumps(jsonable({'time':now,**source.diagnostic(),'acquisition_errors':errors,
            'encoder':None if e is None else {'t':e.t,'q':e.q,'dq':e.dq,'span_s':e.span_s},
            'observations':[{'packet':packet,'accepted':ok} for packet,ok in processed]}),allow_nan=False)+'\n');inputlog.flush()
        return now,e
    def send(refs):
        nonlocal seq,next_deadline
        s=status()
        if s and s['phase'] in ['braking','needs_attention_holding','stopped']:
            raise RuntimeError('Consumer: '+str(s['error']))
        client.sendall((json.dumps({'sequence':seq,'references':refs},allow_nan=False)+'\n').encode())
        seq+=1;next_deadline=refs[-1]['deadline']
    def abort(reason):client.sendall((json.dumps({'abort':reason})+'\n').encode())
    def wait_holding():
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            collect();s=status()
            if s and s['phase']=='needs_attention_holding':return s
            if s and s['phase']=='stopped':raise RuntimeError('Controller stopped')
            time.sleep(.005)
        raise RuntimeError('Brake/hold did not complete')
    def resume():
        nonlocal next_deadline
        s=wait_holding()
        if s['error'] not in ['ball_track_stale','trial_finished','RGB ball warmup failed after setup','ball_start_not_settled']:
            raise RuntimeError('Fault cannot be automatically retried: '+str(s['error']))
        now,e=collect()
        if e is None or np.max(abs(e.q-np.asarray(s['q'])))>.035:
            raise RuntimeError('Actual arm differs from held reference')
        client.sendall((json.dumps({'resume_from_hold':True,'held_q_rad':s['q']})+'\n').encode())
        deadline=time.monotonic()+1
        while time.monotonic()<deadline:
            collect();s=status()
            if s['phase']=='holding' and s.get('error') is None:next_deadline=-float('inf');return
            time.sleep(.002)
        raise RuntimeError('Controller did not resume')
    home=np.asarray(project.control['home_rad'])
    def hold_home(seconds):
        finish=time.monotonic()+seconds
        while time.monotonic()<finish:
            now,e=collect()
            if e is None:raise RuntimeError('encoder_state_stale')
            send([{'deadline':now+.01,'q_rad':home.tolist(),'dq_rad_s':[0.]*6}]);time.sleep(.02)
    def move_home():
        now,e=collect()
        if e is None:raise RuntimeError('encoder_state_stale')
        path=slow_path(e.q,home,project.control);start=time.monotonic()+.05
        for bt in np.arange(0,path.duration+.025,.02):
            while time.monotonic()<start+bt-.02:collect();time.sleep(.002)
            refs=[]
            for dt in [.0005,.0055,.0105,.0155]:
                t=bt+dt;q,v,_=path.at_time(min(t,path.duration))
                refs.append({'deadline':start+t,'q_rad':q,'dq_rad_s':v})
            send(refs);record({'stage':'slow_setup','time':time.monotonic(),'references':refs,'actuation':True})
        while time.monotonic()<next_deadline+.005:collect();time.sleep(.002)
        hold_home(.6);now,e=collect()
        if e is None or np.max(abs(e.q-home))>.035 or np.max(abs(e.dq))>.08:raise RuntimeError('Initial pose not reached')
    error=None
    try:
        finish=time.monotonic()+3
        while time.monotonic()<finish:collect();time.sleep(.02)
        now,e=collect()
        if e is None:raise RuntimeError('No fresh encoders; no motor enabled')
        ipc=ipc_socket_path(owner)
        if attach_control:
            s=status()
            if s is None or not s.get('actuation') or s.get('phase')!='needs_attention_holding' or 'producer_reconnect' not in s.get('capabilities',[]):
                raise RuntimeError('Existing consumer cannot accept a held reconnect')
            if s.get('config_sha256')!=hashlib.sha256(Path(board_config).read_bytes()).hexdigest():raise RuntimeError('Existing controller config identity differs')
            owner_pid=s['pid'];os.kill(owner_pid,0);seq=(s.get('last_sequence') or 0)+1
        else:
            bridge=subprocess.Popen([config['sdk_python'],str(project.root/'board/sdk_bridge.py'),'--config',str(Path(board_config).resolve()),
                '--socket',str(ipc),'--out',str(owner/'consumer'),'--actuate'],env=bridge_environment(config),stdout=sdklog,stderr=subprocess.STDOUT)
        finish=time.monotonic()+10
        while status() is None:
            collect()
            if time.monotonic()>finish:raise RuntimeError('Consumer startup timed out')
            time.sleep(.02)
        if 'resume_from_hold' not in status().get('capabilities',[]):raise RuntimeError('Consumer does not support continuous retries')
        client=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);client.settimeout(.25);client.connect(str(ipc));active=True
        owner_pid=status()['pid']
        if attach_control:resume()
        for index in range(1,trials+1):
            episode=out/'episodes'/f'{index:02d}';episode.mkdir(parents=True,exist_ok=False)
            epilog=AsyncTextLog(episode/'inference.jsonl')
            result={'episode':index,'policy_started':False,'policy_plans':0,'catch_success':None,'error':None}
            started=time.monotonic();plans=0
            if index>1:resume()
            pipe.reset();move_home();pipe.reset()
            ready_since=None;finish=time.monotonic()+12
            while time.monotonic()<finish:
                now,e=collect()
                if e is None:raise RuntimeError('encoder_state_stale')
                send([{'deadline':now+.01,'q_rad':home.tolist(),'dq_rad_s':[0.]*6}])
                state=pipe.tracker.filter.state(now);anchor,_,_=pipe.kin.anchor(e.q,e.dq,project.control['anchor_offset_cup_m'])
                if pipe.status=='ready' and state is not None and state['valid']:
                    ready_since=ready_since or now
                    break
                else:ready_since=None
                record({'stage':'warmup','time':now,'tracking':pipe.tracker.diagnostic,'actuation':True,'episode':index})
                time.sleep(.02)
            if ready_since is None:
                result['error']='ball_start_not_settled';abort(result['error']);wait_holding()
                raise RuntimeError('ball_start_not_settled')
            else:
                while time.monotonic()<next_deadline+.005:collect();time.sleep(.002)
                now=time.monotonic();pipe.start_trial(now);next_tick=now;result['policy_started']=True;policy_start=now
                while pipe.status=='active':
                    time.sleep(max(0,next_tick-time.monotonic()));now,e=collect();s=status()
                    if s and s['phase'] in ['braking','needs_attention_holding','stopped']:raise RuntimeError('Consumer: '+str(s['error']))
                    row=pipe.tick(now);row.update(time=now,stage='policy',actuation=True,episode=index)
                    if 'plan' in row:
                        refs=policy_references(row['plan'],next_tick,transport_delay)
                        row['transport']={'send_time':time.monotonic(),'first_deadline':refs[0]['deadline'],'sequence':seq,'execution_buffer_s':transport_delay}
                        # Send before JSON serialization, flush and per-episode file I/O.
                        # Preserve the trained deadlines and rate, including on a late tick.
                        send(refs);plans+=1
                    record(row)
                    next_tick+=.02
                result['policy_duration_s']=now-policy_start
                result['error']=pipe.reason if pipe.status=='requires_reset' else None
                abort(result['error'] or 'trial_finished');wait_holding()
            result.update(policy_plans=plans,elapsed_s=time.monotonic()-started)
            episodes.append(result);(episode/'report.json').write_text(json.dumps(result,indent=2))
            record({'stage':'episode_finished','time':time.monotonic(),**result,'actuation':True})
            (out/'batch_progress.json').write_text(json.dumps({'requested':trials,'completed':episodes,'holding':True},indent=2))
            epilog.close();epilog=None
        episode=None;resume();move_home();abort('trial_finished');wait_holding()
    except Exception as exc:
        error=str(exc)
        if episode is not None and result is not None and (not episodes or episodes[-1]['episode']!=result['episode']):
            result.update(error=error,policy_plans=plans,elapsed_s=time.monotonic()-started,interrupted=True)
            episodes.append(result);(episode/'report.json').write_text(json.dumps(result,indent=2))
        if client:
            try:abort(error)
            except OSError:pass
    finally:
        if client:client.close()
        source.close();inferlog.close();inputlog.close();sdklog.close()
        if epilog is not None:epilog.close()
        for signum,handler in old_handlers.items():signal.signal(signum,handler)
        report={'requested_trials':trials,'completed_trials':sum(e['policy_started'] for e in episodes),'preparation_attempts':len(episodes),'policy_executed_trials':sum(e['policy_started'] for e in episodes),
                'episodes':episodes,'error':error,'elapsed_s':time.monotonic()-begin,'actuation_started':active,
                'consumer_pid':owner_pid,'controller_owner':str(owner),'attached_existing_controller':bool(attach_control),'catch_success':None,
                'ending':'brake and hold; supported release required' if active else 'controller activation not confirmed; inspect SDK log',
                'source_diagnostic':source.diagnostic()}
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if error:raise RuntimeError(error)
