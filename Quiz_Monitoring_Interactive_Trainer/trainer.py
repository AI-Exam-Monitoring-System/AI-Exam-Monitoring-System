"""Camera-based annotation and incremental fine-tuning for the supplied YOLO26s."""
import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path

NAMES = ["book", "extra_person", "laptop", "phone", "student"]
COLORS = [(45, 180, 240), (180, 70, 220), (230, 160, 40), (50, 80, 240), (80, 210, 80)]
BASE_DIR = Path(__file__).resolve().parent


def normalized(box, w, h):
    c, x1, y1, x2, y2, *_ = box
    x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
    y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError("Bounding box is too small")
    return f"{int(c)} {(x1+x2)/(2*w):.6f} {(y1+y2)/(2*h):.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"


def load_model(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = model.names
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if list(names) != NAMES or model.task != "detect":
        raise ValueError(f"Incompatible classes/task: {names}, {model.task}; expected {NAMES}")
    return model


def device_arg(value):
    if value != "auto":
        return value
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


def letterbox_geometry(w, h, size):
    # Stride-aligned rectangular letterbox for a single camera frame.
    size = max(32, ((int(size)+31)//32)*32)
    gain = min(size/w,size/h)
    nw,nh = round(w*gain),round(h*gain)
    px = (size-nw)%32
    py = (size-nh)%32
    left,top = px//2,py//2
    return nw,nh,left,top,px-left,py-top


def decode_end2end_rows(rows, w, h, geometry, conf):
    import math
    nw,nh,left,top,_,_ = geometry
    sx,sy = nw/w,nh/h
    boxes=[]
    for x1,y1,x2,y2,score,cls in rows:
        if not all(math.isfinite(v) for v in (x1,y1,x2,y2,score,cls)):
            continue
        if score < conf or int(cls) != cls or not 0 <= int(cls) < len(NAMES):
            continue
        x1,x2 = [max(0,min(w,(v-left)/sx)) for v in (x1,x2)]
        y1,y2 = [max(0,min(h,(v-top)/sy)) for v in (y1,y2)]
        if x2-x1 >= 2 and y2-y1 >= 2:
            boxes.append([int(cls),x1,y1,x2,y2,float(score)])
    boxes.sort(key=lambda b:b[-1],reverse=True)
    return boxes[:300]


class CameraPredictor:
    """Use direct end-to-end inference or Ultralytics' standard detection path."""
    def __init__(self,a):
        self.a=a
        self.net=None
        self.wrapper=None
        self.device="manual" if a.manual else device_arg(a.device)
        self.fp16=False
        self.reason=""
        if self.device=="manual":
            print("MANUAL ONLY: draw all target boxes before saving.",flush=True)

    def _load(self, device):
        import torch
        torch.backends.cudnn.benchmark=False
        target=torch.device("cpu" if device=="cpu" else
                            device if str(device).startswith("cuda") else f"cuda:{device}")
        wrapper=load_model(self.a.weights)
        net=wrapper.model
        head=net.model[-1]
        if not bool(getattr(head,"end2end",False)):
            self.wrapper=wrapper
            self.net=net
            self.target=target
            self.fp16=target.type=="cuda" and not self.a.fp32
            print(f"Inference: {target} | standard detection (NMS)",flush=True)
            return
        self.fp16=target.type=="cuda" and not self.a.fp32
        net=net.eval().float().to(target)
        if self.fp16:
            net=net.half()
        self.net=net
        self.target=target
        print(f"Inference: {target} | {'FP16' if self.fp16 else 'FP32'} | end-to-end (no torchvision NMS)",flush=True)

    def _forward(self,frame):
        import torch
        import cv2
        import numpy as np
        if self.net is None:
            self._load(self.device)
        if self.wrapper is not None:
            result=self.wrapper.predict(
                source=frame,imgsz=self.a.imgsz,conf=self.a.conf,
                device=str(self.target),half=self.fp16,verbose=False)[0]
            return [[int(cls),x1,y1,x2,y2,float(score)]
                    for x1,y1,x2,y2,score,cls in result.boxes.data.cpu().tolist()]
        h,w=frame.shape[:2]
        geometry=letterbox_geometry(w,h,self.a.imgsz)
        nw,nh,left,top,right,bottom=geometry
        img=cv2.resize(frame,(nw,nh)) if (nw,nh)!=(w,h) else frame
        img=cv2.copyMakeBorder(img,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
        img=np.ascontiguousarray(img[:,:,::-1].transpose(2,0,1))
        with torch.inference_mode():
            x=torch.from_numpy(img).unsqueeze(0).to(self.target)
            x=(x.half() if self.fp16 else x.float())/255.0
            pred=self.net(x)
            if isinstance(pred,(tuple,list)):
                pred=pred[0]
            if not isinstance(pred,torch.Tensor) or pred.ndim!=3 or pred.shape[0]!=1 or pred.shape[-1]!=6:
                raise RuntimeError(f"Unexpected end-to-end output: {getattr(pred,'shape',type(pred))}")
            rows=pred[0].float().cpu().tolist()
        return decode_end2end_rows(rows,w,h,geometry,self.a.conf)

    def _release(self):
        import gc
        self.net=None
        self.wrapper=None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def predict(self,frame):
        if self.device=="manual":
            return []
        try:
            return self._forward(frame)
        except Exception as exc:
            # Leave the exception scope before releasing GPU tensors.
            self.reason=f"{type(exc).__name__}: {exc}"
        print(f"Inference error on {self.device}: {self.reason}",flush=True)
        self._release()
        if self.device!="cpu":
            self.device="cpu"
            print("GPU failed. Retrying same frame on CPU (new model, FP32).",flush=True)
            try:
                return self._forward(frame)
            except Exception as exc:
                self.reason=f"{type(exc).__name__}: {exc}"
            print(f"CPU inference error: {self.reason}",flush=True)
            self._release()
        # Do not silently label missed objects as negative samples.
        self.device="manual"
        print("MANUAL ONLY: predictions unavailable. Draw ALL visible target objects.",flush=True)
        return []


def save_sample(root, split, session, frame, boxes):
    import cv2
    h, w = frame.shape[:2]
    labels = "\n".join(normalized(b, w, h) for b in boxes)
    if labels:
        labels += "\n"
    folder_i = root / "images" / split / session
    folder_l = root / "labels" / split / session
    folder_i.mkdir(parents=True, exist_ok=True)
    folder_l.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    im, lab = folder_i / (name+".jpg"), folder_l / (name+".txt")
    # A failed label write must not leave an unlabeled image in the dataset.
    ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise OSError("Image encoding failed")
    lab.write_text(labels, encoding="utf-8")
    try:
        im.write_bytes(jpg.tobytes())
    except Exception:
        lab.unlink(missing_ok=True)
        im.unlink(missing_ok=True)
        raise
    return name


def register_session(root, split, session):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
        raise ValueError("Session must contain letters, numbers, _ or - only")
    root.mkdir(parents=True, exist_ok=True)
    p = root / "sessions.json"
    data = json.loads(p.read_text()) if p.exists() else {}
    if session in data and data[session] != split:
        raise ValueError("This session already belongs to another split. Use a truly different recording session.")
    data[session] = split
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_camera_frame(cap, attempts=10):
    """Allow camera warm-up and occasional dropped frames."""
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return frame
        time.sleep(0.05)
    return None


def open_camera(index):
    import cv2
    backends = ([cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
                if os.name == "nt" else [cv2.CAP_ANY])
    for backend in backends:
        # Try the preferred resolution, then the camera's native defaults.
        for preferred_size in (True, False):
            cap = cv2.VideoCapture(index, backend)
            try:
                if cap.isOpened():
                    if preferred_size:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    frame = read_camera_frame(cap, attempts=20)
                    if frame is not None:
                        print(f"Camera {index} ready ({cap.getBackendName()}, "
                              f"{frame.shape[1]}x{frame.shape[0]})")
                        return cap, frame
            except Exception as exc:
                print(f"Camera backend {backend} failed: {exc}", flush=True)
            cap.release()
    raise RuntimeError(
        f"Cannot read camera {index}. Close other camera apps (including main.py), "
        "check Windows camera permissions and the connection, or try --camera 1."
    )


def key_action(key):
    # waitKeyEx retains special keys; lowercase printable ASCII for Caps Lock.
    if key < 0:
        return None
    if key in (3014656, 65535):  # Windows / X11 Delete
        return "delete"
    key &= 0xff
    if 65 <= key <= 90:
        key += 32
    return {32:"freeze", 9:"next", 13:"save", 10:"save", 27:"quit",
            ord("q"):"quit", ord("d"):"delete", ord("0"):"delete",
            ord("s"):"save", ord("n"):"draw", ord("x"):"clear",
            ord("u"):"undo", **{ord(str(i+1)):f"class:{i}" for i in range(5)}}.get(key)


def select_box(boxes, x, y):
    matches = [(i, (b[3]-b[1])*(b[4]-b[2]))
               for i,b in enumerate(boxes)
               if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
    return min(matches, key=lambda z:z[1])[0] if matches else None


def annotate(a):
    import cv2
    import numpy as np
    from collections import deque
    predictor = CameraPredictor(a)
    root = Path(a.dataset).resolve()
    register_session(root, a.split, a.session)
    cap, first_frame = open_camera(a.camera)
    window = "Proctoring Trainer"
    state = dict(frozen=False, boxes=[], selected=None, cls=3, draw=False,
                 start=None, cursor=None, sx=1., sy=1., width=1, height=1,
                 saved=False, undo=[])
    actions = deque()
    hitboxes = []
    message = "LIVE - freeze to review the current frame"
    frame = None
    last_boxes = []
    count = len(list((root/"images"/a.split/a.session).glob("*.jpg")))

    def select(index):
        nonlocal message
        state["selected"] = index
        if index is None:
            message = "No box selected. Click a box or use NEXT/Tab."
        else:
            state["cls"] = state["boxes"][index][0]
            message = f"Selected #{index+1}: {NAMES[state['cls']]}"
        print(message, flush=True)

    def remember():
        state["undo"].append([b.copy() for b in state["boxes"]])

    def mouse(event, x, y, flags, param):
        nonlocal message
        # Clickable controls are independent of keyboard language and focus.
        if event == cv2.EVENT_LBUTTONDOWN:
            for left,top,right,bottom,action,enabled in hitboxes:
                if left <= x < right and top <= y < bottom:
                    if enabled:
                        actions.append(action)
                    return
        if not state["frozen"] or state["saved"]:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if not (0 <= x < state["width"] and 0 <= y < state["height"]):
                return
            pt = (x/state["sx"], y/state["sy"])
            if state["draw"]:
                state["start"] = state["cursor"] = pt
            else:
                select(select_box(state["boxes"], *pt))
        elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and state["start"] is not None:
            # Clamp drawing to the image, even if the pointer leaves the image.
            pt = (max(0,min(state["width"],x))/state["sx"],
                  max(0,min(state["height"],y))/state["sy"])
            if event == cv2.EVENT_MOUSEMOVE:
                state["cursor"] = pt
            else:
                x1,y1 = state["start"]
                x2,y2 = pt
                x1,x2 = sorted((x1,x2)); y1,y2 = sorted((y1,y2))
                if x2-x1 >= 3 and y2-y1 >= 3:
                    remember()
                    state["boxes"].append([state["cls"],x1,y1,x2,y2,None])
                    state["draw"] = False
                    select(len(state["boxes"])-1)
                state["start"] = state["cursor"] = None

    def button(canvas, x, y, width, label, action, enabled=True, active=False):
        color = (78,125,70) if active else ((63,66,72) if enabled else (39,40,43))
        cv2.rectangle(canvas,(x,y),(x+width-2,y+29),color,-1)
        cv2.putText(canvas,label,(x+5,y+19),cv2.FONT_HERSHEY_SIMPLEX,.43,
                    (245,245,245) if enabled else (130,130,130),1,cv2.LINE_AA)
        hitboxes.append((x,y,x+width-2,y+29,action,enabled))

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, mouse)
        while True:
            if not state["frozen"]:
                frame = first_frame if first_frame is not None else read_camera_frame(cap)
                first_frame = None
                if frame is None:
                    raise RuntimeError("Camera stopped returning frames. Check connection and restart.")
                last_boxes = predictor.predict(frame)
                if predictor.device=="manual":
                    message="MANUAL ONLY: freeze and draw ALL target objects."
                elif predictor.reason:
                    message="CPU fallback active - freeze to review."

            boxes = state["boxes"] if state["frozen"] else last_boxes
            h,w = frame.shape[:2]
            # Keep image and all controls visible at typical 768p resolutions.
            scale = min(1., 960/w, 480/h)
            dw,dh = max(1,round(w*scale)),max(1,round(h*scale))
            state.update(sx=dw/w,sy=dh/h,width=dw,height=dh)
            cw = max(dw, 800)
            panel = np.full((dh+160,cw,3), 24, np.uint8)
            panel[:dh,:dw] = cv2.resize(frame,(dw,dh))
            for i,(c,x1,y1,x2,y2,p) in enumerate(boxes):
                p1=(round(x1*state["sx"]),round(y1*state["sy"]))
                p2=(round(x2*state["sx"]),round(y2*state["sy"]))
                selected = state["frozen"] and i == state["selected"]
                color = (255,255,255) if selected else COLORS[c]
                cv2.rectangle(panel,p1,p2,color,4 if selected else 2)
                title = f"#{i+1} {NAMES[c]}" + (f" {p:.2f}" if p is not None else " manual")
                if selected:
                    title += " [SELECTED]"
                tx,ty=max(0,p1[0]),max(18,p1[1]-5)
                ts,_=cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,.5,1)
                cv2.rectangle(panel,(tx,ty-ts[1]-4),(min(cw-1,tx+ts[0]+5),ty+3),(22,22,22),-1)
                cv2.putText(panel,title,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
            if state["start"] is not None and state["cursor"] is not None:
                def screen(pt):
                    return (round(pt[0]*state["sx"]),round(pt[1]*state["sy"]))
                cv2.rectangle(panel,screen(state["start"]),screen(state["cursor"]),COLORS[state["cls"]],2)
            editable = state["frozen"] and not state["saved"]
            selected = state["selected"]
            header = f"{'SAVED' if state['saved'] else 'REVIEW' if state['frozen'] else 'LIVE'} | {a.split}/{a.session} | saved: {count} | boxes: {len(boxes)} | {predictor.device.upper()}"
            cv2.putText(panel,header,(8,dh+19),cv2.FONT_HERSHEY_SIMPLEX,.47,(235,235,235),1,cv2.LINE_AA)
            hitboxes.clear()
            controls = [
                ("RESUME" if state["frozen"] else "FREEZE","freeze",True,False),
                ("NEXT / Tab","next",editable and bool(boxes),False),
                ("DELETE / 0","delete",editable and selected is not None,False),
                ("DRAW / N","draw",editable,state["draw"]),
                ("UNDO / U","undo",editable and bool(state["undo"]),False),
                ("CLEAR / X","clear",editable and bool(boxes),False),
                ("SAVE / Enter","save",editable,False),
            ]
            bw=(cw-16)//len(controls)
            for i,(label,act,enabled,active) in enumerate(controls):
                button(panel,8+i*bw,dh+28,bw,label,act,enabled,active)
            bw=(cw-16)//5
            for i,name in enumerate(NAMES):
                button(panel,8+i*bw,dh+64,bw,f"{i+1} {name}",f"class:{i}",
                       editable,editable and state["cls"]==i)
            selection = "none" if selected is None else f"#{selected+1} {NAMES[boxes[selected][0]]}"
            cv2.putText(panel,f"Selected: {selection} | Draw class: {NAMES[state['cls']]} | Q: quit",
                        (8,dh+113),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,230,230),1,cv2.LINE_AA)
            cv2.putText(panel,message[:115],(8,dh+139),cv2.FONT_HERSHEY_SIMPLEX,.48,
                        (120,230,160),1,cv2.LINE_AA)
            cv2.imshow(window,panel)
            action = key_action(cv2.waitKeyEx(1))
            if action:
                actions.append(action)
            if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                break
            if not actions:
                continue
            action=actions.popleft()
            if action=="quit":
                break
            if action=="freeze":
                if state["frozen"]:
                    state.update(frozen=False,boxes=[],selected=None,draw=False,start=None,
                                 cursor=None,saved=False,undo=[])
                    message="LIVE - freeze to review the current frame"
                else:
                    state.update(frozen=True,boxes=[b.copy() for b in last_boxes],selected=None,
                                 draw=False,saved=False,undo=[])
                    message=("MANUAL ONLY: draw ALL visible target objects." if predictor.device=="manual"
                             else "Review ALL target objects. Click a box or use NEXT.")
                continue
            if not state["frozen"] or state["saved"]:
                continue
            if action=="next":
                if state["boxes"]:
                    idx=0 if state["selected"] is None else (state["selected"]+1)%len(state["boxes"])
                    state.update(draw=False,start=None,cursor=None)
                    select(idx)
            elif action.startswith("class:"):
                state["cls"]=int(action.split(":")[1])
                if state["selected"] is not None:
                    remember()
                    b=state["boxes"][state["selected"]]
                    b[0]=state["cls"]; b[-1]=None
                    message=f"Changed #{state['selected']+1} to {NAMES[state['cls']]}"
            elif action=="draw":
                state.update(draw=True,selected=None,start=None,cursor=None)
                message="Choose a class, then drag on the image."
            elif action=="delete":
                if state["selected"] is None:
                    message="Select a box first (click it or press NEXT/Tab)."
                else:
                    remember()
                    b=state["boxes"].pop(state["selected"])
                    state.update(selected=None,draw=False,start=None,cursor=None)
                    message=f"Deleted {NAMES[b[0]]}. Remaining boxes: {len(state['boxes'])}"
                    print(message,flush=True)
            elif action=="clear":
                remember()
                state.update(boxes=[],selected=None,draw=False,start=None,cursor=None)
                message="All boxes cleared. Add ALL target objects still present."
            elif action=="undo":
                if state["undo"]:
                    state.update(boxes=state["undo"].pop(),selected=None,draw=False,start=None,cursor=None)
                    message="Last edit undone."
            elif action=="save":
                if state["start"] is not None:
                    message="Finish drawing before saving."
                    continue
                try:
                    name=save_sample(root,a.split,a.session,frame,state["boxes"])
                    count+=1
                    state.update(saved=True,draw=False)
                    message=f"Saved! {len(state['boxes'])} labels. Press RESUME."
                    print(f"Saved: {name} | labels={len(state['boxes'])} | total={count}",flush=True)
                except (ValueError,OSError) as exc:
                    message=f"Save failed: {exc}"
                    print(message,flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def inspect_dataset(root, split):
    images=list((root/"images"/split).rglob("*.jpg"))
    counts=[0]*len(NAMES)
    for im in images:
        lab=root/"labels"/split/im.relative_to(root/"images"/split).with_suffix(".txt")
        if not lab.is_file():
            raise ValueError(f"Missing label: {lab}")
        for line in lab.read_text().splitlines():
            parts=line.split()
            if len(parts)!=5:
                raise ValueError(f"Invalid YOLO label: {lab}")
            c=int(parts[0]); x,y,w,h=map(float,parts[1:])
            if not (0<=c<len(NAMES) and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                raise ValueError(f"Invalid YOLO label: {lab}")
            counts[c]+=1
    print(split, "images:",len(images), "objects:",dict(zip(NAMES,counts)))
    return len(images),counts


def train(a):
    root=Path(a.dataset).resolve()
    n,counts=inspect_dataset(root,"train")
    nv,vc=inspect_dataset(root,"val")
    if not n or not nv or not sum(counts) or not sum(vc):
        raise ValueError("Collect annotated train and val sessions with positive boxes first.")
    if min(counts)==0 or min(vc)==0:
        raise ValueError("All original classes must be represented in train and val to reduce forgetting and allow evaluation.")
    if n<200:
        print("WARNING: fewer than 200 training images. Treat results as an experiment.")
    if nv<50:
        print("WARNING: fewer than 50 validation images. Results may be unreliable.")
    for split in ("train","val","test"):
        (root/"images"/split).mkdir(parents=True,exist_ok=True)
        (root/"labels"/split).mkdir(parents=True,exist_ok=True)
    test_n,_=inspect_dataset(root,"test")
    cfg=root/"data.yaml"
    cfg.write_text("path: "+json.dumps(root.as_posix())+"\ntrain: images/train\nval: images/val\n"
                   + ("test: images/test\n" if test_n else "")
                   +"names:\n"+"".join(f"  {i}: {name}\n" for i,name in enumerate(NAMES)),encoding="utf-8")
    device=device_arg(a.device)
    model=load_model(a.weights)
    from ultralytics import YOLO
    batch=a.batch
    stamp=time.strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:6]
    project=Path(a.output).resolve()
    split="test" if test_n else "val"
    print(f"Comparison split: {split}. Keep a separate test session for final evaluation.")
    def evaluate(m,tag):
        r=m.val(data=str(cfg),split=split,imgsz=a.imgsz,device=device,batch=batch,
                project=str(project),name=f"{stamp}_{tag}",plots=True,verbose=False)
        return {k:float(v) for k,v in r.results_dict.items()}
    # Train on a fresh model instance so baseline validation cannot affect training state.
    baseline=evaluate(model,"baseline_eval")
    model=load_model(a.weights)
    model.train(data=str(cfg),epochs=a.epochs,imgsz=a.imgsz,batch=batch,
                device=device,workers=0,lr0=0.0005,optimizer="AdamW",freeze=0,
                patience=8,mosaic=0.2,close_mosaic=5,seed=42,
                project=str(project),name=stamp,exist_ok=False,pretrained=True,resume=False)
    candidate=Path(model.trainer.save_dir)/"weights"/"best.pt"
    if not candidate.is_file():
        raise RuntimeError("Training did not produce best.pt")
    metrics=evaluate(YOLO(str(candidate)),"candidate_eval")
    report={"original":str(Path(a.weights).resolve()),"candidate":str(candidate),
            "evaluation_split":split,"baseline":baseline,"candidate_metrics":metrics}
    (candidate.parent.parent/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Original weights untouched. Review test metrics and false positives before using candidate.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("annotate","train"):
        s=sub.add_parser(name)
        s.add_argument("--weights",default=str(BASE_DIR / "best.pt"))
        s.add_argument("--dataset",default=str(BASE_DIR / "dataset"))
        s.add_argument("--device",default="auto",help="auto, cpu, 0, ...")
        s.add_argument("--imgsz",type=int,default=640)
        if name=="annotate":
            s.add_argument("--manual",action="store_true",help="Annotate without model predictions")
            s.add_argument("--fp32",action="store_true",help="Disable FP16 on GPU")
            s.add_argument("--camera",type=int,default=0)
            s.add_argument("--conf",type=float,default=0.25)
            s.add_argument("--split",choices=["train","val","test"],required=True)
            s.add_argument("--session",required=True)
            s.set_defaults(func=annotate)
        else:
            s.add_argument("--epochs",type=int,default=30)
            s.add_argument("--batch",type=int,default=4)
            s.add_argument("--output",default=str(BASE_DIR / "runs" / "interactive"))
            s.set_defaults(func=train)
    a=p.parse_args()
    a.func(a)


if __name__=="__main__":
    main()
