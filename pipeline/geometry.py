import bisect

import cv2
import numpy as np

from .schemas import MAX_ZOOM


def resolve_panel_frame(entry, panel_name, output_frame):
    panel = entry[panel_name]
    start,end = panel["start"],panel["end"]
    f = min(entry["end"],max(entry["start"],output_frame))
    span = end-start
    if not span:
        return start
    if entry["split_sync_mode"]=="lip_sync_turn":
        if start<=f<=end:
            return f
        # Reflect about the cut boundary, changing source frame every two output frames.
        step = (abs(f-(end if f>end else start))//2)%(2*span)
        offset = min(step,2*span-step)
        return end-offset if f>end else start+offset
    # Round the absolute source coordinate to nearest even, including half-frame ties.
    duration = max(1,entry["end"]-entry["start"])
    quotient,remainder = divmod(start*duration+(f-entry["start"])*span,duration)
    return quotient+int(2*remainder>duration or (2*remainder==duration and quotient%2))


def panel_camera(panel):
    return {**panel,**panel["box"],"mode":"crop"}


def same_shot_camera(entry, index):
    key = ("top_box","bottom_box")[index]
    split_x = entry.get("split_x",[.25,.75])
    box = entry.get(key) or {"x":split_x[index],"y":.5,"zoom":1.}
    return {**entry,"keyframes":[],"interpolation":"static",**box}


def panel_rect(plan,panel,frame):
    x,y,w,h = active_rect(plan,panel)
    l,t,cw,ch = box_rect(w,h,9/8,*pose(panel_camera(panel),frame))
    return x+l,y+t,cw,ch


def composed_frame(read_frame,plan,entry,frame,size=(1080,1920),*,sharpen=False):
    if entry.get("split_kind")!="cross_shot":
        return compose(read_frame(frame),plan,entry,frame,size,sharpen=sharpen)
    images = [read_frame(resolve_panel_frame(entry,k,frame)) for k in ("top_panel","bottom_panel")]
    return compose(images,plan,entry,frame,size,sharpen=sharpen)


def pose(entry, frame):
    base = tuple(float(entry.get(k,d)) for k,d in (("x",.5),("y",.5),("zoom",1.)))
    points = entry.get("keyframes",[])
    mode = entry.get("interpolation","linear")
    if not points or mode=="static":
        return base
    if not isinstance(points[0],dict):
        indexes = [p[0] for p in points]
        return float(np.interp(frame,indexes,[p[1] for p in points])),base[1],base[2]
    t = (frame-entry["start"])/max(1,entry["end"]-entry["start"])
    i = bisect.bisect_right(points,t+1e-12,key=lambda p:p["t_norm"])
    if i==0 or i==len(points):
        p = points[0 if i==0 else -1]
        return p["x"],p["y"],p["zoom"]
    a,b = points[i-1],points[i]
    factor = (t-a["t_norm"])/(b["t_norm"]-a["t_norm"])
    if mode=="ease_in_out":
        factor = factor*factor*(3-2*factor)
    return tuple(a[k]+factor*(b[k]-a[k]) for k in ("x","y","zoom"))


def crop_size(width,height,aspect,zoom):
    cw = max(1,round(min(width,height*aspect)/zoom))
    ch = max(1,round(min(height,width/aspect)/zoom))
    return cw,ch


def box_rect(width,height,aspect,x,y,zoom=1.):
    cw,ch = crop_size(width,height,aspect,max(1.,min(MAX_ZOOM,zoom)))
    left = min(width-cw,max(0,round(x*width-cw/2)))
    top = min(height-ch,max(0,round(y*height-ch/2)))
    return left,top,cw,ch


def active_rect(plan,entry):
    return entry.get("active_rect") or (plan.get("active_x",0),plan["active_y"],
                                        plan.get("active_w") or plan["width"],plan["active_h"])


def scaled_rect(plan,entry,width,height):
    x,y,w,h = active_rect(plan,entry)
    sx,sy = width/plan["width"],height/plan["height"]
    left,top = round(x*sx),round(y*sy)
    return left,top,round((x+w)*sx)-left,round((y+h)*sy)-top


def crop_active(image,plan,entry):
    x,y,w,h = scaled_rect(plan,entry,image.shape[1],image.shape[0])
    return image[y:y+h,x:x+w]


def framing_boxes(plan,entry,frame):
    _,_,w,h = active_rect(plan,entry)
    mode = entry["mode"]
    if mode=="blur_fit":
        return []
    if mode=="split_stack":
        return [box_rect(w,h,9/8,*pose(same_shot_camera(entry,index),frame)) for index in range(2)]
    return [box_rect(w,h,9/16,*pose(entry,frame))]


def clamp_pose(plan, x,y,zoom,aspect=9/16,entry=None):
    _,_,width,height = active_rect(plan,entry or {})
    zoom = float(np.clip(zoom,1.,MAX_ZOOM))
    cw,ch = crop_size(width,height,aspect,zoom)
    halfw,halfh = cw/(2*width),ch/(2*height)
    return float(np.clip(x,halfw,1-halfw)),float(np.clip(y,halfh,1-halfh)),zoom


def recover_detail(plan,entry):
    if plan["height"]<=720:
        return True
    if entry["mode"]=="blur_fit":
        return False
    if entry["mode"]=="split_stack":
        if entry.get("split_kind")=="cross_shot":
            return any(max([entry[key]["box"]["zoom"],*[p["zoom"] for p in entry[key].get("keyframes",[])]])>1.15
                       for key in ("top_panel","bottom_panel"))
        return any(max([box.get("zoom",1),*[p["zoom"] for p in box.get("keyframes",[])]])>1.15
                   for box in (entry.get("top_box") or {},entry.get("bottom_box") or {}))
    zooms = [p["zoom"] for p in entry.get("keyframes",[]) if isinstance(p,dict)]
    return max([entry.get("zoom",1),*zooms])>1.15


def compose(image,plan,entry,frame,size=(1080,1920),*,sharpen=False):
    width,height = size
    cross = entry.get("split_kind")=="cross_shot"
    if cross:
        if not isinstance(image,(list,tuple)) or len(image)!=2:
            raise ValueError("Cross-shot composition requires both mapped source frames")
        pieces = []
        for source,key in zip(image,("top_panel","bottom_panel")):
            panel = entry[key]
            active = crop_active(source,plan,panel)
            frame_id = resolve_panel_frame(entry,key,frame)
            x,y,w,h = box_rect(active.shape[1],active.shape[0],9/8,*pose(panel_camera(panel),frame_id))
            pieces.append(cv2.resize(active[y:y+h,x:x+w],(width,height//2),interpolation=cv2.INTER_LANCZOS4))
        program = np.vstack(pieces)
        thick = max(1,round(height/960))
        program[(height-thick)//2:(height-thick)//2+thick] = (18,13,11)
    else:
        active = crop_active(image,plan,entry)
    if not cross and entry["mode"]=="blur_fit":
        w,h = active.shape[1],active.shape[0]
        x,y,cw,ch = box_rect(w,h,9/16,.5,.5)
        small = cv2.resize(active[y:y+ch,x:x+cw],(135,240),interpolation=cv2.INTER_AREA)
        bg = cv2.resize(cv2.GaussianBlur(small,(0,0),6.),size,interpolation=cv2.INTER_LINEAR)
        scale = min(width/w,height/h)
        fw,fh = max(1,round(w*scale)),max(1,round(h*scale))
        x,y = (width-fw)//2,(height-fh)//2
        bg[y:y+fh,x:x+fw] = cv2.resize(active,(fw,fh),interpolation=cv2.INTER_LANCZOS4)
        program = bg
    elif not cross:
        local = {**entry,"active_rect":[0,0,active.shape[1],active.shape[0]]}
        boxes = framing_boxes(plan,local,frame)
        pieces = []
        for i,(x,y,w,h) in enumerate(boxes):
            out_height = height if len(boxes)==1 else (height//2 if i==0 else height-height//2)
            pieces.append(cv2.resize(active[y:y+h,x:x+w],(width,out_height),
                                     interpolation=cv2.INTER_LANCZOS4))
        program = pieces[0] if len(pieces)==1 else np.vstack(pieces)
    if sharpen:
        # Same 3x3 binomial kernel and amount as FFmpeg's luma-only unsharp.
        luma = cv2.cvtColor(program,cv2.COLOR_BGR2GRAY)
        soft = cv2.GaussianBlur(luma,(3,3),0)
        detail = cv2.addWeighted(luma,.35,soft,-.35,128)
        program = cv2.addWeighted(program,1,cv2.cvtColor(detail,cv2.COLOR_GRAY2BGR),1,-128)
    return program
