import gc
import sys
from bisect import bisect_left
from fractions import Fraction
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from python_speech_features import mfcc
from scipy.io import wavfile

from .geometry import crop_active
from .gpu_check import (ANALYSIS_FREE_MIB, InsufficientVRAM, batch_size, free_memory_mib,
                        is_memory_error, release_memory)
from .vad import speech_analysis, waveform
from .face_alignment import aligned_chip, detect_landmarks
from .video_io import FrameReader

ASD_THRESHOLD = 0.5
MODELS = Path("third_party/models")


class SpeakerModel:
    def __init__(self):
        repo = Path("third_party/LR-ASD")
        preferred = repo / "weight/finetuning_TalkSet.model"
        self.weights = preferred if preferred.is_file() else repo / "weight/pretrain_AVA.model"
        sys.path.insert(0, str(repo))
        try:
            from model.Model import ASD_Model
        finally:
            sys.path.pop(0)
        state = {name.removeprefix("module."): value for name, value in
                 torch.load(self.weights, map_location="cpu", weights_only=True).items()}
        self.net = ASD_Model().cuda().eval()
        self.net.load_state_dict({name[6:]: value for name, value in state.items()
                                  if name.startswith("model.")})
        self.head = torch.nn.Linear(128, 2).cuda().eval()
        self.head.load_state_dict({name: state[f"lossAV.FC.{name}"]
                                   for name in ("weight", "bias")})

    @torch.inference_mode()
    def score(self, samples, faces):
        count = len(faces)
        # Four MFCC hops per 25 fps frame, with padding for the MFCC window.
        samples = np.pad(samples, (0, max(0, count * 640 - len(samples)) + 400))
        features = mfcc(samples, 16000)[:count * 4]
        a = torch.as_tensor(features, device="cuda", dtype=torch.float32)[None]
        v = torch.as_tensor(np.stack(faces), device="cuda", dtype=torch.float32)[None]
        av, _ = self.net(a, v)
        return self.head(av).softmax(dim=-1)[:, 1].tolist()


def face_chip(gray, box, landmarks=None):
    chip = aligned_chip(gray,landmarks)
    if chip is not None:
        return chip
    x, y, w, h = box
    side = max(w, h)
    affine = np.float32([[side / 112, 0, x + w/2 - side/2],
                         [0, side / 112, y + h/2 - side*.38]])
    return cv2.warpAffine(gray, affine, (112, 112),
                          flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def boxed_tracks(images, detector, *, imgsz=640, threshold=.10, step=1):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))),
                          frame_rate=25/step)
    tracker.args.track_low_thresh = min(.10,threshold)
    if imgsz==960:
        tracker.args.track_high_thresh = .19
        tracker.args.new_track_thresh = .20
    size = batch_size(free_memory_mib(),16,8192)
    pending = []
    index = 0
    while True:
        if len(pending)<size:
            pending.extend(islice(images,size-len(pending)))
        if not pending:
            break
        frames = pending[:size]
        try:
            results = detector.predict(frames,batch=size,device=0,half=True,imgsz=imgsz,
                                       conf=threshold,verbose=False)
        except RuntimeError as exc:
            if not is_memory_error(exc):
                raise
            if len(frames)==1:
                raise InsufficientVRAM("face and object detection",free_memory_mib(),
                                       ANALYSIS_FREE_MIB,allocation_failed=True) from exc
        else:
            for frame,result in zip(frames,results,strict=True):
                boxes = tracker.update(result.boxes.cpu().numpy())
                yield index,frame,boxes
                index += step
            del pending[:len(frames)]
            del results, result
            continue
        size = max(1,len(frames)//2)
        release_memory()


def continuous_scores(chips,audio,speaker):
    if audio is None:
        return np.zeros(len(chips))
    total,weights = np.zeros(len(chips)),np.zeros(len(chips))
    for begin in range(0,len(chips),250):
        end = min(begin+275,len(chips))
        blend = np.ones(end-begin)
        if begin:
            blend[:min(25,len(blend))] = np.linspace(.02,1,min(25,len(blend)))
        if end<len(chips):
            blend[-25:] = np.linspace(1,.02,25)
        scores = speaker.score(audio[begin*640:end*640],chips[begin:end])
        total[begin:end] += blend*scores
        weights[begin:end] += blend
        if end==len(chips):
            break
    return total/weights


def track_faces(images, detector, width, height, audio, speaker, landmark_detector, frame_at, *, count):
    tracks = {}
    step = 2 if count>=48 else 1
    for i,frame,boxes in boxed_tracks(islice(images,0,None,step),detector,imgsz=960,threshold=.08,step=step):
        for x1, y1, x2, y2, ident, confidence, _, _ in boxes.tolist():
            box = (x1, y1, x2-x1, y2-y1)
            track = tracks.setdefault(int(ident),[])
            points = detect_landmarks(landmark_detector,frame,box) if len(track)%3==0 else None
            track.append((i,box,confidence,points))
    output = []
    for tid, track in tracks.items():
        begin = 0
        while begin < len(track):
            end = begin + 1
            first = track[begin][0]
            while end < len(track) and track[end][0]-track[end-1][0] <= 4:
                end += 1
            observed = track[begin:end]
            last = track[end-1][0]
            frames = np.arange(first,last+1)
            indices = [row[0] for row in observed]
            boxes = np.array([row[1] for row in observed])
            boxes = np.column_stack([np.interp(frames,indices,boxes[:,axis]) for axis in range(4)])
            points = [(i,(landmarks-np.array(box[:2]))/np.maximum(1.,box[2:])) for i,box,_,landmarks
                      in observed if landmarks is not None]
            transforms = {}
            if points:
                indices_landmarks,normalized = zip(*points)
                keys = np.asarray(normalized).reshape(-1,10)
                for j,(i,box) in enumerate(zip(frames,boxes)):
                    if min(abs(i-p) for p in indices_landmarks)<=4:
                        rel = np.array([np.interp(i,indices_landmarks,keys[:,axis])
                                        for axis in range(10)]).reshape(5,2)
                        transforms[j] = rel*box[2:]+box[:2]
            scores = np.zeros(len(frames))
            if audio is not None:
                chips = [face_chip(cv2.cvtColor(frame_at(int(i)),cv2.COLOR_BGR2GRAY),box,transforms.get(j))
                         for j,(i,box) in enumerate(zip(frames,boxes))]
                scores = continuous_scores(chips,audio[first*640:(last+1)*640],speaker)
            confidence = np.interp(frames,indices,[row[2] for row in observed])
            for j,(i,(x,y,w,h)) in enumerate(zip(frames,boxes)):
                points = transforms.get(j)
                output.append(dict(sample=i, id=tid, x=(x+w/2)/width, y=(y+h/2)/height,
                                   w=w/width, h=h/height, confidence=float(confidence[j]),
                                   score=float(scores[j]),lip_sync_confidence=float(scores[j]),
                                   landmarks=(points/[width,height]).tolist() if points is not None else None))
            begin = end
    return output


def track_objects(images, yolo, width, height, step=1):
    output, previous = [], {}
    for i,_,boxes in boxed_tracks(islice(images,0,None,step),yolo,step=step):
        for x1, y1, x2, y2, ident, conf, kind, _ in boxes.tolist():
            ident = int(ident)
            x, y = (x1+x2)/(2*width), (y1+y2)/(2*height)
            w, h = (x2-x1)/width, (y2-y1)/height
            px, py = previous.get(ident, (x, y))
            motion = min(1., 25/step * np.hypot(x-px, y-py))
            previous[ident] = x, y
            score = float(conf * np.sqrt(w*h) * (1 + motion) * (1.2 if kind == 0 else 1))
            output.append(dict(sample=i, id=ident, x=x, y=y, w=w, h=h, confidence=conf,
                               score=score, motion=float(motion), class_id=int(kind)))
    return output


def proxy_slice(reader, first, count, plan, shot):
    for index in range(first,first+count):
        yield crop_active(reader.read(index),plan,shot)


def native_faces(faces,shot,proxy_first,source_first,fps):
    tracks = {}
    for detection in faces:
        tracks.setdefault(detection["id"],[]).append(detection)
    output = []
    for group in tracks.values():
        breaks = np.flatnonzero(np.diff([d["sample"] for d in group])>1)+1
        for batch in np.split(np.arange(len(group)),breaks):
            records = [group[i] for i in batch]
            times = [float(source_first+Fraction(proxy_first+d["sample"],25)*fps) for d in records]
            left = max(shot["start"],round(times[0]))
            right = min(shot["end"],round(times[-1]))
            frames = np.arange(left,right+1)
            scores = np.interp(frames,times,[d["score"] for d in records])
            geometry = ("x","y","w","h","confidence")
            values = np.column_stack([np.interp(frames,times,[d[k] for d in records]) for k in geometry])
            nearest = np.clip(np.rint((frames-source_first)*25/float(fps)).astype(int)-proxy_first,
                              records[0]["sample"],records[-1]["sample"])
            for frame,sample,score,shape in zip(frames,nearest,scores,values):
                reference = records[sample-records[0]["sample"]]
                output.append({**reference,**dict(zip(geometry,map(float,shape))),
                               "frame":int(frame),"sample":int(sample),"score":float(score),
                               "lip_sync_confidence":float(score)})
    return output


@torch.inference_mode()
def separate_vocals(mix_path, vocals_path):
    from demucs.apply import apply_model
    from demucs.htdemucs import HTDemucs
    from demucs.pretrained import get_model
    from torchaudio.functional import resample

    with torch.serialization.safe_globals([
            HTDemucs,Fraction,np.dtype,np.dtypes.Float64DType,
            (np._core.multiarray.scalar,"numpy.core.multiarray.scalar")]):
        model = get_model("955717e8", repo=MODELS / "demucs").eval().cuda()
    rate, mix = wavfile.read(mix_path,mmap=True)
    block = len(mix) if len(mix)<=180*rate else 90*rate
    mono = np.empty((len(mix)*16000+rate-1)//rate,dtype=np.int16)
    last = 0
    for first in range(0,len(mix),block):
        start = max(0,first-rate)
        wave = torch.from_numpy(mix[start:first+block].T.copy()).cuda().float().div_(32768)
        ref = wave.mean(dim=0)
        mean, scale = ref.mean(), ref.std().clamp_min(1e-6)
        with torch.autocast("cuda", dtype=torch.float16):
            stems = apply_model(model, ((wave-mean)/scale)[None], shifts=0, split=True,
                                overlap=.12, device="cuda")
        vocals = stems[0, model.sources.index("vocals")].float().mean(dim=0)*scale + mean
        chunk = resample(vocals,rate,16000).clamp(-1,1).mul(32767).short().cpu().numpy()
        offset = start*16000//rate
        overlap = last-offset
        if overlap:
            ramp = np.linspace(0,1,overlap,dtype=np.float32)
            mono[offset:last] = np.rint(mono[offset:last]*(1-ramp)+chunk[:overlap]*ramp)
        last = offset+len(chunk)
        mono[offset+overlap:last] = chunk[overlap:]
        del wave,ref,stems,vocals
    del model
    wavfile.write(vocals_path, 16000, mono)
    return mono


def audio_intelligence(meta,folder):
    began = perf_counter()
    if not meta["audio"]:
        return {"analysis_timings":{"vocals":0.,"vad_waveform":0.}}
    audio = separate_vocals(folder/"mix.wav",folder/"vocals.wav")
    gc.collect()
    torch.cuda.empty_cache()
    vocal_time = perf_counter()-began
    began = perf_counter()
    rate, source_audio = wavfile.read(folder/"mix.wav",mmap=True)
    speech = speech_analysis(audio,meta,folder)
    peaks = waveform(source_audio,rate)
    return dict(**speech,waveform=peaks,audio_analysis="htdemucs_silero_yamnet_whisper_ecapa",
                analysis_timings={"vocals":round(vocal_time,3),"vad_waveform":round(perf_counter()-began,3)})


def analyze(meta, folder, journal=None):
    from ultralytics import YOLO

    cv2.setNumThreads(2)
    fps = Fraction(meta["fps"])
    audio = wavfile.read(folder/"vocals.wav",mmap=True)[1] if meta["audio"] else None
    speaker = face_detector = yolo = landmark_detector = None
    with FrameReader(folder/"proxy.mp4",cache=8) as reader:
        native = [meta["first"]+min(meta["frames"]-1,round(i*fps/25)) for i in range(reader.count)]
        for i,shot in enumerate(meta["shots"]):
            if journal and journal.restore(i,shot):
                continue
            first = bisect_left(native,shot["start"])
            stop = bisect_left(native,shot["end"]+1,lo=first)
            shot["proxy_samples"] = [first,stop]
            faces,objects = [],[]
            if stop>first:
                if speaker is None:
                    speaker = SpeakerModel()
                    face_detector = YOLO(str(MODELS/"yolov8n-face.pt"))
                    yolo = YOLO(str(MODELS/"yolo11n-seg.pt"))
                    landmark_detector = cv2.FaceDetectorYN.create(str(MODELS/"yunet.onnx"),"",(128,128),.55)
                height,width = crop_active(reader.read(first),meta,shot).shape[:2]
                faces = track_faces(proxy_slice(reader,first,stop-first,meta,shot),face_detector,width,height,
                                    None if audio is None else audio[first*640:stop*640],speaker,landmark_detector,
                                    lambda i:crop_active(reader.read(first+i),meta,shot),count=stop-first)
                step = 4 if any(d["score"]>=ASD_THRESHOLD for d in faces) else 2
                objects = track_objects(proxy_slice(reader,first,stop-first,meta,shot),yolo,width,height,step)
            for detection in objects:
                detection["sample"] = int(detection["sample"])
                detection["frame"] = native[first+detection["sample"]]
            faces = native_faces(faces,shot,first,meta["first"],fps)
            begin,end = shot["start"],shot["end"]+1
            words = [w for w in meta.get("transcript",[]) if w["end"]>begin and w["start"]<end]
            shot.update(transcript=" ".join(w["text"] for w in words),words=words,
                        clause_boundaries=[f for f in meta.get("clause_boundaries",[]) if begin<=f<end],
                        audio_speakers=[{**s,"start":max(begin,s["start"]),"end":min(end,s["end"])}
                                        for s in meta.get("audio_speakers",[])
                                        if s["end"]>begin and s["start"]<end])
            shot.update(faces=faces,objects=objects)
            if journal:
                journal.save(i,shot)
            if (i+1)%10==0 or i+1==len(meta["shots"]):
                print(f"Analyzed {i+1}/{len(meta['shots'])} shots",flush=True)
    repo = Path("third_party/LR-ASD/weight")
    preferred = repo/"finetuning_TalkSet.model"
    meta["asd_weights"] = str(preferred if preferred.is_file() else repo/"pretrain_AVA.model")
    return meta
