"""Same preprocessing/decoding contract, avoiding FP32 image roundtrip and rejected anchors."""
import math
import cv2
import numpy as np

def inputs_for_bgr(im):
    h,w=im.shape[:2];r=min(640/h,640/w);nw,nh=round(w*r),round(h*r)
    if (nw,nh)!=(w,h):im=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
    left=round((640-nw)/2-.1);top=round((640-nh)/2-.1)
    im=cv2.copyMakeBorder(im,top,640-nh-top,left,640-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
    data=cv2.cvtColor(im,cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y=data[:409600].reshape(1,640,640,1)
    uv=np.empty((1,320,320,2),np.uint8);uv[0,:,:,0]=data[409600:512000].reshape(320,320);uv[0,:,:,1]=data[512000:614400].reshape(320,320)
    return y,uv,dict(ratio=r,left=left,top=top,width=w,height=h)

def detect(outputs,meta,threshold=.15,iou=.7):
    cutoff=math.log(threshold/(1-threshold));boxes=[];points=[];scores=[];classes=[]
    for i,stride in enumerate((8,16,32)):
        cls,reg,kpt=outputs[3*i:3*i+3];h,w=cls.shape[1:3];cls=cls.reshape(-1,2)
        logits=cls.max(1);ids=np.flatnonzero(logits>=cutoff)
        if not len(ids):continue
        c=cls[ids].argmax(1);score=1/(1+np.exp(-np.clip(logits[ids],-80,80)))
        grid=np.column_stack((ids%w,ids//w)).astype(np.float32)
        distribution=reg.reshape(-1,4,16)[ids];distribution-=distribution.max(-1,keepdims=True)
        np.exp(distribution,out=distribution);distribution/=distribution.sum(-1,keepdims=True)
        ltrb=(distribution*np.arange(16,dtype=np.float32)).sum(-1);centers=(grid+.5)*stride
        xy1=centers-ltrb[:,:2]*stride;xy2=centers+ltrb[:,2:]*stride
        raw=kpt.reshape(-1,3)[ids];point=np.concatenate(((raw[:,:2]*2+grid)*stride,1/(1+np.exp(-np.clip(raw[:,2:3],-80,80)))),1)
        boxes.append(np.concatenate((xy1,xy2-xy1),1));points.append(point);scores.append(score);classes.append(c)
    if not boxes:return []
    boxes=np.concatenate(boxes);points=np.concatenate(points);scores=np.concatenate(scores);classes=np.concatenate(classes);keep=[]
    for c in (0,1):
        ids=np.flatnonzero(classes==c)
        if not len(ids):continue
        selected=cv2.dnn.NMSBoxes(boxes[ids].tolist(),scores[ids].tolist(),threshold,iou)
        keep.extend(ids[np.asarray(selected).reshape(-1)].tolist())
    rows=[]
    for j in sorted(keep,key=lambda j:-scores[j])[:100]:
        box=boxes[j].copy();box[2:]+=box[:2];point=points[j,:2].copy()
        box-=np.array([meta['left'],meta['top'],meta['left'],meta['top']],np.float32);box/=meta['ratio']
        point-=np.array([meta['left'],meta['top']],np.float32);point/=meta['ratio']
        box[[0,2]]=np.clip(box[[0,2]],0,meta['width']);box[[1,3]]=np.clip(box[[1,3]],0,meta['height'])
        rows.append(dict(class_id=int(classes[j]),label=['ball','cup_target'][classes[j]],confidence=float(scores[j]),bbox_xyxy=box.tolist(),point_xy=point.tolist(),point_confidence=float(points[j,2])))
    return rows
