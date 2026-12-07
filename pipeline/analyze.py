import gc
import sys
import subprocess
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

from .media import ff, seconds
from .vad import vocal_intervals, waveform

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


def frames(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot decode {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def face_chip(gray, box):
    x, y, w, h = box
    side = max(w, h)
    affine = np.float32([[side / 112, 0, x + w/2 - side/2],
                         [0, side / 112, y + h/2 - side*.38]])
    return cv2.warpAffine(gray, affine, (112, 112),
                          flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def boxed_tracks(images, detector):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))),
                          frame_rate=25)
    index = 0
    while batch := list(islice(images, 16)):
        results = detector.predict(batch, batch=16, device=0, half=True, imgsz=640,
                                   conf=.10, verbose=False)
        for frame, result in zip(batch, results):
            boxes = tracker.update(result.boxes.cpu().numpy())
            yield index, frame, boxes
            index += 1


def track_faces(images, detector, width, height, audio, speaker):
    tracks = {}
    for i, frame, boxes in boxed_tracks(images, detector):
        if len(boxes):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for x1, y1, x2, y2, ident, confidence, _, _ in boxes.tolist():
            box = (x1, y1, x2-x1, y2-y1)
            tracks.setdefault(int(ident), []).append((i, box, confidence, face_chip(gray, box)))
    output = []
    for tid, track in tracks.items():
        begin = 0
        while begin < len(track):
            end = begin + 1
            first = track[begin][0]
            while end < len(track) and track[end][0]-first < 100 and track[end][0]-track[end-1][0] <= 5:
                end += 1
            visible = {i: (box, confidence, chip) for i, box, confidence, chip in track[begin:end]}
            last = track[end-1][0]
            chips = [visible[min(visible, key=lambda k: abs(k-i))][2]
                     for i in range(first, last + 1)]
            scores = (speaker.score(audio[first*640:(last+1)*640], chips)
                      if audio is not None else [0.] * len(chips))
            for i, ((x, y, w, h), confidence, _) in visible.items():
                output.append(dict(sample=i, id=tid, x=(x+w/2)/width, y=(y+h/2)/height,
                                   w=w/width, h=h/height, confidence=confidence,
                                   score=scores[i-first]))
            begin = end
    return output


def track_objects(images, yolo, width, height, step=1):
    output, previous = [], {}
    for i, _, boxes in boxed_tracks(islice(images, 0, None, step), yolo):
        i *= step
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


def proxy_slice(path, first, count):
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for index in range(count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read proxy frame {first+index}")
            yield frame
    finally:
        capture.release()


@torch.inference_mode()
def separate_vocals(mix_path, vocals_path):
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from torchaudio.functional import resample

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


def make_proxy(meta, tmp, fps):
    proxy, mix = tmp / "proxy.mp4", tmp / "mix.wav"
    width = min(640, meta["width"]) // 2 * 2
    full_h = max(2, round(width * meta["height"] / meta["width"] / 2) * 2)
    height = max(2, round(full_h * meta["active_h"] / meta["height"] / 2) * 2)
    top = min(full_h-height, round(full_h * meta["active_y"] / meta["height"] / 2) * 2)
    count = max(1, round(Fraction(meta["frames"]*25, 1) / fps))
    common = ["-loglevel", "error", "-ss", seconds(meta["first"], fps)]
    encode = ["-map", "0:v:0", "-frames:v", count, "-c:v", "h264_nvenc",
              "-preset", "p1", "-cq", 18, "-g", 25, proxy]
    audio = (["-map", "0:a:0", "-t", seconds(meta["frames"], fps),
              "-ac", 2, "-ar", 44100, "-c:a", "pcm_s16le", mix] if meta["audio"] else [])
    filters = f"fps=25:start_time=0,scale_cuda={width}:{full_h}:format=nv12"
    if height != full_h:
        filters += f",hwdownload,format=nv12,crop={width}:{height}:0:{top}"
    filters += ",setsar=1"
    try:
        ff([*common, "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-i", meta["source"], "-vf", filters, *encode, *audio], stderr=subprocess.PIPE)
        meta["proxy_decode"] = "nvdec"
    except subprocess.CalledProcessError as exc:
        print(f"Proxy is using CPU decode: {exc.stderr.decode(errors='replace').strip()}", flush=True)
        meta["proxy_decode"] = "cpu_fallback"
        ff([*common, "-i", meta["source"], "-vf",
            f"fps=25:start_time=0,scale={width}:{full_h},crop={width}:{height}:0:{top},setsar=1",
            *encode, *audio])
    return proxy, mix, width, height, count


def analyze(meta, tmp):
    from ultralytics import YOLO

    cv2.setNumThreads(2)
    fps = Fraction(meta["fps"])
    started = perf_counter()
    proxy, mix, width, height, count = make_proxy(meta, tmp, fps)
    proxy_time = perf_counter()-started
    started = perf_counter()
    audio = separate_vocals(mix, tmp / "vocals.wav") if meta["audio"] else None
    gc.collect()
    torch.cuda.empty_cache()
    vocal_time = perf_counter()-started
    print(f"Single proxy {proxy_time:.2f}s, Demucs vocals {vocal_time:.2f}s", flush=True)
    speaker = SpeakerModel()
    face_detector = YOLO(str(MODELS / "yolov8n-face.pt"))
    meta.update(version=3, asd_weights=str(speaker.weights),
                audio_analysis="htdemucs_vocals" if meta["audio"] else None,
                analysis_timings={"proxy": round(proxy_time, 3), "vocals": round(vocal_time, 3)})
    started = perf_counter()
    if audio is not None:
        meta["vocal_intervals"] = vocal_intervals(audio, fps, meta["first"], meta["frames"])
        rate, source_audio = wavfile.read(mix, mmap=True)
        meta["waveform"] = waveform(source_audio, rate)
    meta["analysis_timings"]["vad_waveform"] = round(perf_counter()-started, 3)
    native = [meta["first"] + min(meta["frames"]-1, round(i*fps/25)) for i in range(count)]
    yolo = None
    stream = frames(proxy)
    try:
        for number, shot in enumerate(meta["shots"], 1):
            first = bisect_left(native, shot["start"])
            stop = bisect_left(native, shot["end"]+1, lo=first)
            n = stop-first
            shot["proxy_samples"] = [first, stop]
            faces = track_faces(islice(stream, n), face_detector, width, height,
                                None if audio is None else audio[first*640:stop*640], speaker)
            objects = []
            if n:
                if yolo is None:
                    yolo = YOLO(str(MODELS / "yolo11n.pt"))
                step = 4 if any(d["score"] >= ASD_THRESHOLD for d in faces) else 1
                objects = track_objects(proxy_slice(proxy, first, n), yolo, width, height, step)
            for detection in faces + objects:
                detection["frame"] = native[first+detection["sample"]]
            shot.update(faces=faces, objects=objects)
            if number % 10 == 0 or number == len(meta["shots"]):
                print(f"Analyzed {number}/{len(meta['shots'])} shots", flush=True)
    finally:
        stream.close()
    return meta
