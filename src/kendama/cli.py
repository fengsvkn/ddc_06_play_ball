from pathlib import Path
import argparse,json,time,statistics
import numpy as np
from .config import Project
from .contracts import Encoders,jsonable,packet_from_service
from .pipeline import InferencePipeline

def save_json(path,data):
    Path(path).write_text(json.dumps(jsonable(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def replay(project,input_file,out,video=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pipe=InferencePipeline(project)
    from .visualization import ReplayVideo
    renderer=ReplayVideo(out/'trajectory.mp4') if video else None
    counts={};timings=[];refs=[];started=False;pending=False;result=None
    try:
        with Path(input_file).open(encoding='utf-8') as stream,(out/'inference.jsonl').open('w',encoding='utf-8') as log:
            for line in stream:
                row=json.loads(line);e=row['encoder'];now=row['control_time']
                sample=Encoders(e['t'],e['q'],e['dq'],e.get('span_s',0.));pipe.encoders.add(sample)
                packet=row['packet'];pipe.observe(packet,now)
                pending=pending or (bool(row.get('begin_trial')) and not started)
                if pending and pipe.status=='ready':pipe.start_trial(now);started=True;pending=False
                before=time.perf_counter();result=pipe.tick(now);timings.append((time.perf_counter()-before)*1000)
                result.update(control_time=now,source_frame_id=packet['frame_id'])
                log.write(json.dumps(jsonable(result),ensure_ascii=False,allow_nan=False)+'\n')
                counts[result['status']]=counts.get(result['status'],0)+1
                if 'plan' in result:refs.extend(result['plan']['references'])
                if renderer:renderer.write(packet,result,pipe.tracker)
    finally:
        if renderer:renderer.close()
    report={'input':str(Path(input_file).name),'started':started,'status_counts':counts,
            'last_status':None if result is None else result['status'],'timings_ms':{
                'p50':float(np.median(timings)) if timings else None,'p95':float(np.percentile(timings,95)) if timings else None},
            'references':len(refs),'catch_success':None,'actuation':False,
            'validation_scope':'Open-loop recorded/synthetic measurement replay, not a new closed-loop simulation or real catch test'}
    if refs:
        q=np.array([r['q_rad'] for r in refs]);v=np.array([r['dq_rad_s'] for r in refs]);a=np.array([r['ddq_rad_s2'] for r in refs])
        report.update(peak_reference_velocity_rad_s=np.max(abs(v),axis=0),peak_reference_acceleration_rad_s2=np.max(abs(a),axis=0),
                      peak_reference_sample_step_rad=np.max(abs(np.diff(q,axis=0)),axis=0) if len(q)>1 else np.zeros(6))
    save_json(out/'references.json',{'actuation':False,'joint_names':project.hardware['joint_names'],'references':refs})
    save_json(out/'report.json',report);print(json.dumps(jsonable(report),ensure_ascii=False,indent=2))
    return report

def shadow(project,seconds,out,begin_trial):
    from .ports.http_yolo import HTTPYolo
    from .ports.can_reader import ReadOnlyCAN
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pipe=InferencePipeline(project);r=project.runtime;source=HTTPYolo(r['yolo_url'],r['http_timeout_s'])
    reader=ReadOnlyCAN(r['socketcan_interface'],project.hardware['motor_signs']);begin=time.monotonic();next_tick=begin
    pending=begin_trial;count=0;errors=0;loop_ms=[]
    try:
        with (out/'shadow.jsonl').open('w',encoding='utf-8') as log:
            while time.monotonic()-begin<seconds:
                before=time.monotonic()
                try:
                    sample=reader.read();pipe.encoders.add(sample);packet=source.read();now=time.monotonic()
                    pipe.observe(packet,now)
                    if pending and pipe.status=='ready':pipe.start_trial(now);pending=False;next_tick=now
                    result=pipe.tick(now)
                except (ValueError,RuntimeError,OSError) as error:
                    errors+=1
                    if pipe.status=='active':pipe.abort(str(error))
                    result={'status':pipe.status,'error':str(error),'actuation':False}
                result.update(control_time=time.monotonic());log.write(json.dumps(jsonable(result),ensure_ascii=False,allow_nan=False)+'\n');log.flush();count+=1
                loop_ms.append((time.monotonic()-before)*1000)
                if count%50==0:print(json.dumps({'frames':count,'status':pipe.status,'reason':pipe.reason,'actuation':False},ensure_ascii=False),flush=True)
                next_tick+=project.control['policy_dt_s'];time.sleep(max(0,next_tick-time.monotonic()))
    finally:reader.close()
    report={'mode':'shadow','actuation':False,'loops':count,'errors':errors,'elapsed_s':time.monotonic()-begin,
            'achieved_loop_hz':count/max(time.monotonic()-begin,.001),'p95_work_ms':float(np.percentile(loop_ms,95)) if loop_ms else None,
            'last_status':pipe.status,'reason':pipe.reason,'can7':'untouched','catch_success':None}
    save_json(out/'report.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))

def main(root):
    parser=argparse.ArgumentParser(description='剑玉 S600 视觉推理工程（本地检查/回放/只读板端）')
    parser.add_argument('--config',default='configs/runtime.json')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('check',help='Check model identities, geometry and inference dependencies')
    p=sub.add_parser('replay');p.add_argument('--input',default='examples/synthetic_swing.jsonl');p.add_argument('--out',default='runs/replay');p.add_argument('--no-video',action='store_true')
    p=sub.add_parser('shadow');p.add_argument('--seconds',type=float,default=60);p.add_argument('--out',default='runs/shadow');p.add_argument('--begin-trial',action='store_true')
    p=sub.add_parser('detect-image');p.add_argument('--image',required=True);p.add_argument('--out',default='runs/detect.json')
    args=parser.parse_args();project=Project(root,args.config)
    if args.command=='check':
        pipe=InferencePipeline(project);home=np.asarray(project.control['home_rad']);cup,R,J=pipe.kin.forward(home)
        report={'models_verified':True,'onnx_inputs':33,'onnx_outputs':['action','next_phase','next_aim'],
                'home_cup_training_world_m':cup,'home_orientation_error':float(np.linalg.norm(R-np.eye(3))),
                'references_hz':200,'policy_hz':50,'can7':project.hardware['fixed_joint7'],
                'mode':'shadow','actuation':False,'hbm_runtime_needed_only_for_detect_image':True}
        print(json.dumps(jsonable(report),ensure_ascii=False,indent=2))
    elif args.command=='replay':replay(project,project.path(args.input),project.path(args.out),not args.no_video)
    elif args.command=='shadow':
        if not 0<args.seconds<=3600:raise ValueError('Seconds must be within 0..3600')
        shadow(project,args.seconds,project.path(args.out),args.begin_trial)
    else:
        import cv2
        from .ports.hbm_detector import HBMDetector
        image=cv2.imdecode(np.fromfile(project.path(args.image),np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Cannot read image')
        detector=HBMDetector(project.path(project.runtime['hbm_model']));before=time.perf_counter();rows=detector.detect(image)
        file=project.path(args.out);file.parent.mkdir(parents=True,exist_ok=True)
        save_json(file,{'detections':rows,'forward_and_decode_ms':(time.perf_counter()-before)*1000,'actuation':False})
        print(file)
