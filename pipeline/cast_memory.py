from collections import defaultdict, deque
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from .depth_focus import box_bounds


class CastMemory:
    def __init__(self, fps):
        from facenet_pytorch import InceptionResnetV1

        original = os.environ.get("TORCH_HOME")
        os.environ["TORCH_HOME"] = str(Path("third_party/models/torch-cache"))
        try:
            self.net = InceptionResnetV1(pretrained="vggface2").cuda().half().eval()
        finally:
            if original is None:
                os.environ.pop("TORCH_HOME",None)
            else:
                os.environ["TORCH_HOME"] = original
        self.window = round(180*fps)
        self.people = {}
        self.next_id = 1

    def snapshot(self):
        return {"next_id":self.next_id,"people":{label:[(frame,vector.tolist(),lead)
                for frame,vector,lead in records] for label,records in self.people.items()}}

    def restore(self,state):
        self.next_id = state["next_id"]
        self.people = {label:deque((frame,np.asarray(vector,dtype=np.float32),lead)
                       for frame,vector,lead in records) for label,records in state["people"].items()}

    @torch.inference_mode()
    def update(self, shot, frames):
        groups = defaultdict(list)
        for det in shot["faces"]:
            groups[det["id"]].append(det)
        crops, track_ids = [], []
        for sample,image in frames:
            h,w = image.shape[:2]
            for ident,group in groups.items():
                det = min(group,key=lambda d:abs(d["sample"]-sample))
                if abs(det["sample"]-sample)>3 or det["confidence"]<.55 or det["h"]<.055:
                    continue
                x,y,r,b = box_bounds(det,w,h,1.10)
                if min(r-x,b-y)<12:
                    continue
                crop = cv2.resize(image[y:b,x:r],(160,160),interpolation=cv2.INTER_LINEAR)
                crops.append(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                track_ids.append(ident)
        embeddings = defaultdict(list)
        for start in range(0,len(crops),16):
            pixels = torch.from_numpy(np.stack(crops[start:start+16])).cuda().half()
            pixels = (pixels.permute(0,3,1,2)-127.5)/128.
            for ident, vector in zip(track_ids[start:start+16],self.net(pixels).float().cpu().numpy()):
                embeddings[ident].append(vector)
        now = shot["start"]
        for label, records in list(self.people.items()):
            while records and records[0][0] < now-self.window:
                records.popleft()
            if not records:
                del self.people[label]
        # One cast identity may only occupy one overlapping track in a frame.
        assigned = {}
        for ident in sorted(embeddings,key=lambda x:len(embeddings[x]),reverse=True):
            group = groups[ident]
            positions = {d["sample"] for d in group}
            vec = np.mean(embeddings[ident],axis=0)
            vec /= max(float(np.linalg.norm(vec)),1e-6)
            candidates = []
            for label, records in self.people.items():
                if positions & assigned.get(label,set()):
                    continue
                mean = np.mean([r[1] for r in records],axis=0)
                similarity = float(vec @ mean/max(1e-6,float(np.linalg.norm(mean))))
                candidates.append((similarity,label))
            similarity, label = max(candidates,default=(0.,None))
            if similarity < .62:
                label = f"C{self.next_id}"
                self.next_id += 1
                self.people[label] = deque()
            assigned.setdefault(label,set()).update(positions)
            lead = (len(positions)+2*sum(max(0,d["score"]-.5) for d in group))/25
            self.people[label].append((now,vec,lead))
            for det in group:
                det["cast_id"] = label
        leads = {label:sum(record[2] for record in records) for label,records in self.people.items()}
        shot["scene_lead"] = max(leads,key=leads.get) if leads else None
        for det in shot["faces"]:
            det["lead_score"] = round(leads.get(det.get("cast_id"),0.),3)
