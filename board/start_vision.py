"""S600 vision entry. Reuse a compatible held controller without releasing it."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,re,subprocess,time

RESUMABLE={'ball_track_stale','trial_finished','RGB ball warmup failed after setup','ball_start_not_settled'}

def process_alive(pid):
    try:return bool(Path(f'/proc/{int(pid)}/cmdline').read_bytes())
    except (FileNotFoundError,ProcessLookupError):return False

def controller_owner(deploy,identity):
    alive=[]
    for path in (deploy/'evidence').glob('*/control/consumer/status.json'):
        s=json.loads(path.read_text())
        if s['phase']!='stopped' and process_alive(s['pid']):alive.append((path,s))
    if len(alive)>1:raise RuntimeError('Multiple controller owners; startup rejected')
    if not alive:return None
    path,s=alive[0]
    if (not s.get('actuation') or s['phase']!='needs_attention_holding' or
        s.get('config_sha256')!=identity or 'producer_reconnect' not in s.get('capabilities',[])):
        raise RuntimeError('Controller is busy or cannot reconnect; existing owner left running')
    if s.get('error') not in RESUMABLE:
        raise RuntimeError('Existing controller holding after non-resumable fault: '+str(s.get('error'))+
            f'; PID={s["pid"]}. Support the arm first (release disables motors), then run: '
            f'{deploy}/.venv/bin/python {deploy}/project/board/release_held_controller.py --release-supported. '
            'After the arm is stable and hands are clear, rerun start_vision.py.')
    return path.parent.parent

def stop_publishers(deploy,publish):
    # Only stop visualization and read-only sources, never the motor owner.
    (publish/'trial_view.stop').touch();pids=[]
    for entry in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=entry.read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if any(x.endswith(b'/board/trial_view.py') for x in args) and str(publish).encode() in args:pids.append(int(entry.parent.name))
    for pidfile in (deploy/'evidence').glob('*/preview.pid'):
        pid=int(pidfile.read_text().strip())
        if process_alive(pid):(pidfile.parent/'stop').touch();pids.append(pid)
    finish=time.monotonic()+8
    while any(process_alive(pid) for pid in pids):
        if time.monotonic()>finish:raise RuntimeError('Previous preview has not closed; new publisher not started')
        time.sleep(.1)
    (publish/'trial_view.stop').unlink(missing_ok=True)

def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--actuate',action='store_true');p.add_argument('--trials',type=int,default=20)
    p.add_argument('--deploy-root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--launch-id')
    a=p.parse_args()
    if not 1<=a.trials<=20:raise ValueError('trials must be 1..20')
    launch_id=a.launch_id or datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if not re.fullmatch('[A-Za-z0-9_-]{1,80}',launch_id):raise ValueError('Invalid launch id')
    d=a.deploy_root.resolve();project=d/'project';python=d/'.venv/bin/python';config=d/'board_config.json'
    statusfile=d/'evidence/launch_requests'/f'{launch_id}.json';statusfile.parent.mkdir(parents=True,exist_ok=True)
    def status(phase,**extra):
        row=dict(phase=phase,pid=os.getpid(),launch_id=launch_id,actuate=a.actuate,requested_trials=a.trials,**extra)
        temp=statusfile.with_suffix('.part');temp.write_text(json.dumps(row,ensure_ascii=False),encoding='utf-8');temp.replace(statusfile)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    status('preflight');lock=(d/'evidence/vision_launcher.lock').open('a');recording=None;t=None
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owner=controller_owner(d,hashlib.sha256(config.read_bytes()).hexdigest()) if a.actuate else None
        publish=d/'evidence/visualization/live';publish.mkdir(parents=True,exist_ok=True);stop_publishers(d,publish)
        t=d/'evidence'/('vision_run_'+launch_id);t.mkdir(parents=True,exist_ok=False)
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        if not a.actuate:
            child=subprocess.Popen([str(python),str(project/'board/live_inference_view.py'),'--out',str(t),'--publish-dir',str(publish),'--seconds','3600'],
                env=env,stdout=(t/'preview.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
            (t/'preview.pid').write_text(str(child.pid));finish=time.monotonic()+15
            while child.poll() is None and time.monotonic()<finish:
                latest=publish/'latest.json'
                if latest.exists():
                    row=json.loads(latest.read_text())
                    if row.get('read_only') and row.get('control_time',0)>time.monotonic()-1:
                        status('preview_running',run=str(t),preview_pid=child.pid,actuation=False);return
                time.sleep(.1)
            (t/'stop').touch();raise RuntimeError('Read-only preview did not start; inspect preview.log')
        duration=min(1200,a.trials*32+30)
        view=subprocess.Popen([str(python),str(project/'board/trial_view.py'),'--trial',str(t),'--out',str(publish),'--seconds',str(duration)],
            env=env,stdout=(t/'visualization.log').open('w'),stderr=subprocess.STDOUT)
        (t/'view.pid').write_text(str(view.pid))
        recording=subprocess.Popen([str(python),str(project/'board/record_preview.py'),'--out',str(t),'--seconds',str(duration)],
            env=env,stdout=(t/'recording.log').open('w'),stderr=subprocess.STDOUT)
        (t/'recording.pid').write_text(str(recording.pid))
        cmd=[str(python),str(project/'run.py'),'batch-robot','--board-config',str(config),'--out',str(t/'control'),'--trials',str(a.trials),'--actuate']
        if owner:cmd+=['--attach-control',str(owner)]
        (t/'launch.json').write_text(json.dumps({'command':cmd,'existing_owner':None if owner is None else str(owner)},indent=2))
        status('preparing',run=str(t),existing_owner=None if owner is None else str(owner))
        child=subprocess.Popen(cmd,env=env,stdout=(t/'robot_console.txt').open('w'),stderr=subprocess.STDOUT);announced=False
        while child.poll() is None:
            consumer=(owner or t/'control')/'consumer/status.json'
            if not announced and consumer.exists():
                s=json.loads(consumer.read_text())
                if s.get('actuation') and s.get('phase') in ('holding','running'):
                    status('controller_active',run=str(t),consumer_pid=s['pid'],controller_phase=s['phase']);announced=True
            time.sleep(.2)
        code=child.returncode;(t/'robot.exit').write_text(str(code))
        reportfile=t/'control/report.json';report=json.loads(reportfile.read_text()) if reportfile.exists() else {}
        status('holding_fault' if code else 'finished_holding',run=str(t),exit_code=code,report=report)
        if code:raise SystemExit(code)
    except Exception as exc:
        status('failed',error=str(exc),run=None if t is None else str(t));raise SystemExit(1)
    finally:
        if recording is not None:
            (t/'recording.stop').touch()
            try:recording.wait(timeout=8)
            except subprocess.TimeoutExpired:print('Recorder still closing; motor owner left running',flush=True)
        lock.close()
    # The SDK owner remains enabled after the batch.

if __name__=='__main__':main()
