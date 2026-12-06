"""Record BPU raw RGB and native YOLO/FLOW/PRED overlay; never access CAN."""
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
    frames=0;errors=0;begin=time.monotonic();tick=begin;matches=0
    try:
        with (out/'raw_detections.jsonl').open('w') as log:
            while time.monotonic()-begin<args.seconds and not (out/'recording.stop').exists():
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8082/raw.jpg',timeout=.5) as r:
                        image=cv2.imdecode(np.frombuffer(r.read(),np.uint8),1);rgb_frame_id=r.headers.get('X-Frame-Id')
                    with urllib.request.urlopen('http://127.0.0.1:8082/frame.jpg',timeout=.5) as r:
                        overlay=cv2.imdecode(np.frombuffer(r.read(),np.uint8),1);overlay_frame_id=r.headers.get('X-Frame-Id')
                    with urllib.request.urlopen('http://127.0.0.1:8082/detections.json',timeout=.5) as r:packet=json.load(r)
                    if image is None or overlay is None or image.shape[:2]!=(480,640) or overlay.shape[:2]!=(480,640):raise ValueError('Wrong camera frame')
                    matched=rgb_frame_id==overlay_frame_id==str(packet.get('frame_id'));matches+=matched
                    log.write(json.dumps({'t':time.monotonic(),'rgb_frame_id':rgb_frame_id,'overlay_frame_id':overlay_frame_id,'published_frame_match':matched,'packet':packet})+'\n');log.flush()
                    raw_writer.write(image)
                    writer.write(overlay);frames+=1
                except (OSError,ValueError,KeyError) as exc:errors+=1;log.write(json.dumps({'error':str(exc),'t':time.monotonic()})+'\n')
                tick+=.05
                if time.monotonic()-tick>.05:tick=time.monotonic()
                time.sleep(max(0,tick-time.monotonic()))
    finally:writer.release();raw_writer.release()
    (out/'recording_report.json').write_text(json.dumps({'frames':frames,'errors':errors,'elapsed_s':time.monotonic()-begin,'video_fps':20,'same_published_frame_sets':matches,'scope':'Native optimized BPU YOLO/FLOW/PRED overlay; raw/overlay/JSON independently sampled, IDs retained; not exposure-synchronized','actuation':False},indent=2))

if __name__=='__main__':main()
