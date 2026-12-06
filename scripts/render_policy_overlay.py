"""Render recorded RGB and time-labelled policy estimates; no hardware access."""
from pathlib import Path
import argparse,bisect,json,sys
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kendama.tracking import CameraGeometry


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--episode-offset',type=int,default=0)
    a=parser.parse_args();geometry=CameraGeometry(Path(__file__).resolve().parents[1]/'configs/calibration.json')
    rgb=cv2.VideoCapture(str(a.run/'real_rgb.mp4'));fps=rgb.get(cv2.CAP_PROP_FPS) or 20
    records=[json.loads(s) for s in (a.run/'raw_detections.jsonl').read_text().splitlines()]
    records=[r for r in records if 'error' not in r]
    policies=[json.loads(s) for s in (a.run/'control/inference.jsonl').read_text().splitlines()]
    policies=[r for r in policies if r.get('stage')=='policy' and r.get('ball_estimate_m') is not None];ts=[r['time'] for r in policies]
    writer=cv2.VideoWriter(str(a.out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,480));assert writer.isOpened()
    trail=[];j=0;meta=[]
    try:
        while True:
            ok,im=rgb.read()
            if not ok or j>=len(records):break
            rec=records[j];paint=im.copy();t=rec['t'];i=bisect.bisect_right(ts,t)-1
            row=policies[i] if i>=0 and t-ts[i]<.12 else None
            if row is not None:
                if row.get('episode') is not None:
                    cv2.putText(paint,f"TRIAL {row['episode']+a.episode_offset:02d}",(10,52),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),2)
                uv=geometry.project(row['ball_estimate_m']);pred=row.get('estimate_source')=='dynamics_prediction'
                if uv is not None and np.isfinite(uv).all() and np.max(abs(uv))<10000:
                    point=tuple(np.rint(uv).astype(int));trail.append((t,point,pred))
                    trail=[p for p in trail if t-p[0]<1.5]
                    for last,current in zip(trail,trail[1:]):
                        if current[0]-last[0]>.15:continue
                        if current[2]:
                            pa=np.array(last[1]);pb=np.array(current[1]);distance=np.linalg.norm(pb-pa)
                            for x in np.arange(0,distance,8):
                                cv2.line(paint,tuple((pa+(pb-pa)*x/max(1,distance)).astype(int)),tuple((pa+(pb-pa)*min(x+4,distance)/max(1,distance)).astype(int)),(255,190,60),2)
                        else:cv2.line(paint,last[1],current[1],(255,190,60),2)
                    cv2.circle(paint,point,8,(255,190,60),2)
                    label='PREDICTED' if pred else 'RGB + KF'
                    cv2.putText(paint,label,(max(0,min(500,point[0]+10)),max(45,min(430,point[1]+20))),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,190,60),1)
                age=row.get('frame_age_s',0)
                cv2.putText(paint,f"Estimate age {age*1000:.0f} ms / 600 ms",(10,455),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,190,60),1)
            else:cv2.putText(paint,'No current policy estimate',(10,455),cv2.FONT_HERSHEY_SIMPLEX,.55,(150,150,150),1)
            cv2.putText(im,'REAL RGB 640x480',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),2)
            cv2.putText(paint,'POLICY TRAJECTORY (time sampled overlay)',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),2)
            writer.write(np.hstack([im,paint]))
            meta.append({'frame_index':j,'rgb_published_id':rec.get('rgb_frame_id'),'rgb_sample_time':t,
                'episode':None if row is None or row.get('episode') is None else row['episode']+a.episode_offset,
                'policy_time':None if row is None else row['time'],'estimate_source':None if row is None else row.get('estimate_source'),
                'scope':'Separate RGB and telemetry sampling; approximate overlay, not exposure synchronized'})
            j+=1
    finally:rgb.release();writer.release()
    a.out.with_suffix('.frames.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({'frames':j,'fps':fps,'actuation':False,'out':str(a.out)}))


if __name__=='__main__':main()
