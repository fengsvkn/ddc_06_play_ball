"""Record real RGB plus raw YOLO trajectories; never import or command the SDK."""
from pathlib import Path
import argparse,json,time,urllib.request
import cv2,numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seconds',type=float,default=45)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(out/'real_rgb_trajectory.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(640,480))
    raw_writer=cv2.VideoWriter(str(out/'real_rgb.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(640,480))
    if not writer.isOpened():raise RuntimeError('Cannot create video')
    if not raw_writer.isOpened():writer.release();raise RuntimeError('Cannot create raw video')
    tracks={0:[],1:[]};frames=0;errors=0;begin=time.monotonic();tick=begin
    try:
        with (out/'raw_detections.jsonl').open('w') as log:
            while time.monotonic()-begin<args.seconds and not (out/'recording.stop').exists():
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8081/frame.jpg',timeout=.5) as r:
                        image=cv2.imdecode(np.frombuffer(r.read(),np.uint8),1);rgb_frame_id=r.headers.get('X-Frame-Id')
                    with urllib.request.urlopen('http://127.0.0.1:8082/detections.json',timeout=.5) as r:packet=json.load(r)
                    if image is None or image.shape[:2]!=(480,640):raise ValueError('Wrong camera frame')
                    log.write(json.dumps({'t':time.monotonic(),'rgb_frame_id':rgb_frame_id,'packet':packet})+'\n');log.flush()
                    raw_writer.write(image)
                    for row in packet.get('raw_detections',[]):
                        k=row['class_id'];xy=tuple(np.round(row['point_xy']).astype(int))
                        if k not in tracks:continue
                        tracks[k].append(xy);tracks[k]=tracks[k][-120:]
                        color=(0,180,255) if k==0 else (0,255,70)
                        if len(tracks[k])>1:cv2.polylines(image,[np.array(tracks[k],np.int32)],False,color,1)
                        cv2.circle(image,xy,5,color,2);cv2.putText(image,('ball' if k==0 else 'cup')+f" {row['confidence']:.2f}",xy,0,.4,color,1)
                    cv2.putText(image,f"REAL RGB  t={time.monotonic()-begin:.2f}s",(10,25),0,.6,(255,255,255),2)
                    writer.write(image);frames+=1
                except (OSError,ValueError,KeyError) as exc:errors+=1;log.write(json.dumps({'error':str(exc),'t':time.monotonic()})+'\n')
                tick+=.05;time.sleep(max(0,tick-time.monotonic()))
    finally:writer.release();raw_writer.release()
    (out/'recording_report.json').write_text(json.dumps({'frames':frames,'errors':errors,'elapsed_s':time.monotonic()-begin,'video_fps':20,'scope':'Real preview and detector overlay; independently sampled HTTP endpoints, not exposure-synchronized','actuation':False},indent=2))

if __name__=='__main__':main()
