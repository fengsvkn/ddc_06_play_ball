"""Exercise the actual SDK interpreter and IPC scheduler without motor commands."""
from pathlib import Path
import argparse,json,os,socket,subprocess,time
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();c=json.loads(Path(args.config).read_text());out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update(PYTHONPATH=c['pythonpath'],LD_LIBRARY_PATH=str(Path(c['native_library']).parent),
                                    STARTOUCH_RAW_MIT_PASSTHROUGH='1',STARTOUCH_RAW_MIT_CAN_HZ='200',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    command=[c['sdk_python'],str(Path(__file__).with_name('sdk_bridge.py')),'--config',args.config,
             '--socket',str(out/'sdk.sock'),'--out',str(out/'consumer')]
    check_command=command.copy();check_command[-1]=str(out/'sdk_check')
    check=subprocess.run(check_command+['--check-only'],env=env,capture_output=True,text=True,timeout=15)
    (out/'sdk_dry_run.txt').write_text(check.stdout+check.stderr)
    if check.returncode:raise RuntimeError('SDK dry_run failed')
    with (out/'transport.log').open('w') as logfile:
        process=subprocess.Popen(command,env=env,stdout=logfile,stderr=subprocess.STDOUT)
        client=None
        try:
            deadline=time.monotonic()+10
            while not (out/'consumer/status.json').exists() or not (out/'sdk.sock').exists():
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Dry consumer startup failed')
                time.sleep(.01)
            client=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);client.connect(str(out/'sdk.sock'))
            begin=time.monotonic()+.06;expected=[]
            for batch in range(50):
                while time.monotonic()<begin+batch*.02-.025:time.sleep(.001)
                refs=[]
                for index in range(4):
                    number=batch*4+index+1;t=begin+batch*.02+index*.005
                    q=np.array([0,.85,-1.55,.7,0,0]);q[0]=number*.00001
                    refs.append({'deadline':t,'q_rad':q.tolist(),'dq_rad_s':[0.]*6});expected.append(t)
                client.sendall((json.dumps({'sequence':batch,'references':refs})+'\n').encode())
            while time.monotonic()<expected[-1]+.03:time.sleep(.002)
            client.close();client=None;process.wait(timeout=3)
        finally:
            if client:client.close()
            if process.poll() is None:process.terminate();process.wait(timeout=3)
    observed={}
    for line in (out/'consumer/commands.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['actuation']:raise RuntimeError('Unexpected actuation')
        index=round(row['q'][0]/.00001)-1
        if 0<=index<len(expected) and row['phase']=='dry_transport':observed.setdefault(index,row['t'])
    delays=np.array([observed[i]-expected[i] for i in observed])*1000
    report={'actuation':False,'can7':'untouched','sdk_dry_run_exit':check.returncode,'transport_exit':process.returncode,
            'sent_references':len(expected),'applied_references':len(observed),
            'application_lateness_ms':{'median':float(np.median(delays)) if len(delays) else None,
                                       'p95':float(np.percentile(delays,95)) if len(delays) else None,
                                       'max':float(np.max(delays)) if len(delays) else None},
            'scope':'Actual SDK interpreter in dry_run and Unix IPC scheduler; excludes CAN motor dynamics'}
    report['passed']=check.returncode==0 and process.returncode==0 and len(observed)==len(expected) and bool(np.max(delays)<12)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Dry transport acceptance failed')

if __name__=='__main__':main()
