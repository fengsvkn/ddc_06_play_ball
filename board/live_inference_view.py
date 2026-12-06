"""Real RGB + encoders inference, published to the read-only dashboard.

No SDK is imported and no references are sent. Only the established STATE
reader is used. Model evaluation starts when genuine tracking and trained
initial pose are both available; absent measurements are never synthesized.
"""
from pathlib import Path
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kendama.config import Project
from kendama.contracts import jsonable
from kendama.pipeline import InferencePipeline
from kendama.ports.live_inputs import LiveInputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--seconds',type=float,default=3600)
    parser.add_argument('--publish-dir')
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    publish=Path(args.publish_dir) if args.publish_dir else out;publish.mkdir(parents=True,exist_ok=True)
    project=Project(Path(__file__).resolve().parents[1],'configs/runtime_s600.json')
    pipe=InferencePipeline(project);source=LiveInputs(project).start()
    began=time.monotonic();next_tick=began;loops=0;onnx_calls=0;last_observation=None
    counts={};pending_reset=False
    try:
        with (out/'inference.jsonl').open('w',encoding='utf-8') as log:
            while time.monotonic()-began<args.seconds and not (out/'stop').exists():
                now=time.monotonic()
                if pending_reset:pipe.reset();pending_reset=False
                processed,errors=source.drain(pipe,now)
                if processed:last_observation=processed[-1][0]
                e=pipe.encoders.current(now)
                pose_error=None if e is None else float(np.max(abs(e.q-np.asarray(project.control['home_rad']))))
                if pipe.status=='ready' and pose_error is not None and pose_error<=project.runtime['trial_start_home_tolerance_rad']:
                    pipe.start_trial(now);next_tick=now
                result=pipe.tick(now)
                if 'action' in result:onnx_calls+=1
                result['tracking']=pipe.tracker.diagnostic
                state=pipe.tracker.filter.state(now)
                result['ball_kf_pixel']=None
                if state is not None and state['valid']:
                    result['ball_kf_pixel']=pipe.tracker.geometry.project(state['position'])
                    result['ball_estimate_m']=state['position']
                    result['ball_velocity_estimate_m_s']=state['velocity']
                    result['frame_age_s']=state['age_s']
                result['preview_reason']=pipe.reason or pipe.tracker.diagnostic.get('reason')
                if pipe.status=='ready' and pose_error is not None and pose_error>project.runtime['trial_start_home_tolerance_rad']:
                    result['preview_reason']='waiting_for_trained_initial_pose'
                result.update(control_time=now,source_frame_id=None if last_observation is None else last_observation['frame_id'],
                              encoder=None if e is None else {'t':e.t,'q':e.q,'dq':e.dq,'span_s':e.span_s},
                              pose_error_rad=pose_error,source_diagnostic=source.diagnostic(),acquisition_errors=errors,
                              onnx_calls=onnx_calls,loops=loops,read_only=True,actuation=False)
                payload=json.dumps(jsonable(result),ensure_ascii=False,allow_nan=False)
                log.write(payload+'\n')
                if loops%50==0:log.flush()
                temp=publish/'latest.json.part';temp.write_text(payload,encoding='utf-8');os.replace(temp,publish/'latest.json')
                counts[pipe.status]=counts.get(pipe.status,0)+1
                pending_reset=pipe.status in ('requires_reset','finished')
                loops+=1;next_tick+=.02
                if now-next_tick>.02:next_tick=time.monotonic()
                time.sleep(max(0,next_tick-time.monotonic()))
    finally:
        source.close()
        (out/'report.json').write_text(json.dumps(jsonable({'loops':loops,'onnx_calls':onnx_calls,'status_counts':counts,
            'elapsed_s':time.monotonic()-began,'source_diagnostic':source.diagnostic(),'actuation':False}),indent=2),encoding='utf-8')


if __name__=='__main__':main()
