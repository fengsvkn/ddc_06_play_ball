"""Publish a running real trial's existing log telemetry, without accessing CAN."""
from pathlib import Path
import argparse,json,os,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kendama.tracking import CameraGeometry

class Tail:
    def __init__(self,path):self.path=path;self.file=None;self.latest=None;self.buffer=''
    def poll(self):
        if self.file is None:
            if not self.path.exists():return None
            self.file=self.path.open(encoding='utf-8')
        self.buffer+=self.file.read()
        pieces=self.buffer.split('\n');self.buffer=pieces.pop()
        for line in reversed(pieces):
            if not line:continue
            self.latest=json.loads(line);break
        return self.latest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--trial',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--seconds',type=float,default=300);a=parser.parse_args()
    trial=Path(a.trial);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    geometry=CameraGeometry(Path(__file__).resolve().parents[1]/'configs/calibration.json')
    policies=Tail(trial/'control/inference.jsonl');inputs=Tail(trial/'control/inputs.jsonl')
    start=time.monotonic();last_policy_time=None;calls=0;loops=0;bridge={}
    while time.monotonic()-start<a.seconds and not (out/'trial_view.stop').exists():
        now=time.monotonic();row=policies.poll() or {};sample=inputs.poll() or {}
        if row.get('stage')=='policy' and row.get('time')!=last_policy_time:
            if 'action' in row:calls+=1
            last_policy_time=row.get('time')
        status=row.get('status') or row.get('stage') or 'preflight'
        reason=row.get('reason') or row.get('error') or row.get('tracking',{}).get('reason')
        owner=trial/'control'
        if (owner/'controller_owner.json').exists():
            try:owner=Path(json.loads((owner/'controller_owner.json').read_text())['path'])
            except json.JSONDecodeError:pass
        consumer=owner/'consumer/status.json'
        if consumer.exists():
            try:
                bridge=json.loads(consumer.read_text())
                if bridge.get('phase') in ['braking','needs_attention_holding','stopped']:
                    status=bridge['phase'];reason=bridge.get('error') or reason
            except json.JSONDecodeError:pass
        fresh_policy=0<=now-row.get('time',0)<.2
        encoder=sample.get('encoder') if now-sample.get('time',0)<.1 else None
        point=geometry.project(row['ball_estimate_m']).tolist() if fresh_policy and row.get('ball_estimate_m') is not None else None
        progress={}
        if (trial/'control/batch_progress.json').exists():
            try:progress=json.loads((trial/'control/batch_progress.json').read_text())
            except json.JSONDecodeError:pass
        result={'status':status,'preview_reason':reason,'control_time':now,'source_frame_id':row.get('tracking',{}).get('frame_id'),
                'encoder':encoder,'action':row.get('action') if fresh_policy else None,'tracking':row.get('tracking',{}),
                'ball_kf_pixel':point,'frame_age_s':row.get('frame_age_s'),'onnx_calls':calls,'loops':loops,
                'estimate_source':row.get('estimate_source'),
                'prediction_confidence':row.get('prediction_confidence'),'position_sigma_m':row.get('position_sigma_m'),
                'actuation':bridge.get('phase')!='stopped' and bridge.get('actuation',False),'read_only':False,'trial':str(trial),
                'episode':row.get('episode'),'batch_completed':len(progress.get('completed',[])),
                'batch_requested':progress.get('requested'),
                'source_diagnostic':{k:sample.get(k) for k in ['counts','encoder_source']}}
        temp=out/'latest.json.part';temp.write_text(json.dumps(result),encoding='utf-8');os.replace(temp,out/'latest.json')
        loops+=1;time.sleep(.02)

if __name__=='__main__':main()
