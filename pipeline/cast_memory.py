"""Quality-weighted ArcFace identities and scene-local voice bindings."""
from collections import defaultdict
import os
from pathlib import Path

import cv2
import numpy as np

from .face_alignment import aligned_chip, detect_landmarks
from .gpu_check import HardwareError


class CastMemory:
    def __init__(self,fps):
        import onnxruntime as ort

        root = Path("third_party/models")
        weight = Path(os.environ.get("REFRAMER_ARCFACE_MODEL",str(root/"w600k_r50.onnx")))
        if weight.is_absolute() or not weight.resolve().is_relative_to(root.resolve()):
            raise ValueError("ArcFace weights must be inside third_party/models")
        if not weight.is_file():
            raise FileNotFoundError("Run python -m pipeline.fetch_models to provision ArcFace")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        error = "ArcFace requires the CUDA ONNX Runtime provider. Run setup.ps1 and check the NVIDIA driver."
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise HardwareError(error)
        ort.preload_dlls()
        providers = [("CUDAExecutionProvider",{"gpu_mem_limit":1536*1024**2,
                                               "arena_extend_strategy":"kSameAsRequested"})]
        self.net = ort.InferenceSession(str(weight),sess_options=options,providers=providers)
        self.net.disable_fallback()
        if self.net.get_providers()[0]!="CUDAExecutionProvider":
            raise HardwareError(error)
        print("ArcFace provider CUDAExecutionProvider",flush=True)
        self.input = self.net.get_inputs()[0].name
        self.landmarks = cv2.FaceDetectorYN.create(str(root/"yunet.onnx"),"",(128,128),.55)
        self.fps = fps
        self.scene = None
        self.people = {}
        self.leads = {}
        self.affinity = {}
        self.next_id = 1

    def snapshot(self):
        return dict(next_id=self.next_id,scene=self.scene,leads=self.leads,
                    affinity=self.affinity,
                    people={key:vector.tolist() for key,vector in self.people.items()})

    def restore(self,state):
        self.next_id,self.scene = state["next_id"],state["scene"]
        self.leads,self.affinity = state["leads"],state["affinity"]
        self.people = {key:np.asarray(vector,dtype=np.float32) for key,vector in state["people"].items()}

    def update(self,shot,frames):
        scene = shot.get("scene_id",0)
        if scene!=self.scene:
            self.scene,self.leads,self.affinity = scene,{},{}
        groups = defaultdict(list)
        for det in shot["faces"]:
            groups[det["id"]].append(det)
        samples = []
        for time,image in frames:
            h,w = image.shape[:2]
            for ident,group in groups.items():
                det = min(group,key=lambda d:abs(d["sample"]-time))
                if abs(det["sample"]-time)>3 or det["confidence"]<.35 or det["h"]<.025:
                    continue
                landmarks = det.get("landmarks")
                if landmarks is None:
                    x,y,bw,bh = (det[key] for key in ("x","y","w","h"))
                    landmarks = detect_landmarks(self.landmarks,image,((x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h))
                else:
                    landmarks = np.asarray(landmarks)*[w,h]
                pixels = aligned_chip(image,landmarks)
                if pixels is None:
                    continue
                left,right,nose = landmarks[:3]
                span = max(1.,np.linalg.norm(right-left))
                facing = np.clip(1-abs(np.linalg.norm(nose-left)-np.linalg.norm(nose-right))/span,.12,1.)
                quality = float(det["confidence"]*max(.10,det.get("sharpness_score",.35))*facing)
                samples.append((ident,quality,pixels))
        vectors = defaultdict(list)
        for start in range(0,len(samples),16):
            batch = samples[start:start+16]
            images = np.asarray([image[:,:,::-1] for _,_,image in batch],dtype=np.float32)
            images = np.ascontiguousarray(((images-127.5)/127.5).transpose(0,3,1,2))
            values = self.net.run(None,{self.input:images})[0]
            for (ident,weight,_),vector in zip(batch,values):
                vectors[ident].append((weight,vector/max(1e-6,np.linalg.norm(vector))))
        occupied = defaultdict(set)
        for ident in sorted(vectors,key=lambda key:sum(w for w,_ in vectors[key]),reverse=True):
            group = groups[ident]
            times = {d["sample"] for d in group}
            vector = np.average([v for _,v in vectors[ident]],axis=0,weights=[w for w,_ in vectors[ident]])
            vector /= max(1e-6,np.linalg.norm(vector))
            similarity,label = max(((float(vector @ ref),key) for key,ref in self.people.items()
                                    if not times & occupied[key]),default=(0.,None))
            if similarity<.43:
                label = f"C{self.next_id}"
                self.next_id += 1
            else:
                vector = .82*self.people[label]+.18*vector
                vector /= max(1e-6,np.linalg.norm(vector))
            self.people[label] = vector
            occupied[label].update(times)
            self.leads[label] = self.leads.get(label,0.)+len(times)/25
            for detection in group:
                detection["cast_id"] = label
        shot["scene_lead"] = max(self.leads,key=self.leads.get,default=None)
        shot["scene_screen_time"] = {key:round(value,2) for key,value in self.leads.items()}
        for span in shot.get("audio_speakers",[]):
            counts = defaultdict(set)
            for d in shot["faces"]:
                if d.get("cast_id") and d["score"]>.75 and span["start"]<=d["frame"]<span["end"]:
                    counts[d["cast_id"]].add(d["frame"])
            evidence = [key for key,frames in counts.items() if len(frames)>=max(2,.12*self.fps)]
            votes = self.affinity.setdefault(span["speaker"],{})
            if len(evidence)==1:
                label = evidence[0]
                votes[label] = votes.get(label,0)+len(counts[label])
            if votes:
                best = max(votes,key=votes.get)
                if votes[best]>=.60*sum(votes.values()):
                    span["cast_id"] = best
        visible = {d.get("cast_id") for d in shot["faces"] if d.get("face_visible",True)}
        speaking = any(d["score"]>.58 for d in shot["faces"])
        shot["has_voiceover"] = bool(shot.get("transcript") and shot.get("audio_speakers") and not speaking
                                     and not any(s.get("cast_id") in visible and s.get("cast_id")
                                                 for s in shot["audio_speakers"]))
        for d in shot["faces"]:
            d["lead_score"] = round(self.leads.get(d.get("cast_id"),0.),3)
