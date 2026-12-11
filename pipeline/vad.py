"""Speech, word timing, and scene-local audio speaker clusters."""
import csv
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .gpu_check import (ANALYSIS_FREE_MIB, HardwareError, InsufficientVRAM, batch_size,
                        free_memory_mib, is_memory_error, require_free)

MODEL_ROOT = Path("third_party/models")
RATE = 16000


def speech_intervals(samples):
    from silero_vad import get_speech_timestamps, load_silero_vad

    if not len(samples):
        return []
    model = load_silero_vad(onnx=True)
    return [(span["start"],span["end"]) for span in get_speech_timestamps(
        samples,model,sampling_rate=RATE,threshold=.45,min_speech_duration_ms=160,
        min_silence_duration_ms=140,speech_pad_ms=0)]


def dialogue_intervals(samples,intervals):
    """Remove sustained music and singing from Silero's speech candidates."""
    import onnxruntime as ort

    if not intervals:
        return []
    folder = MODEL_ROOT/"yamnet"
    if not (folder/"yamnet.onnx").is_file():
        raise FileNotFoundError("Run python -m pipeline.fetch_models to provision YAMNet")
    with (folder/"yamnet_class_map.csv").open(encoding="utf-8",newline="") as source:
        labels = {row["display_name"]:int(row["index"]) for row in csv.DictReader(source)}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    network = ort.InferenceSession(str(folder/"yamnet.onnx"),sess_options=options,
                                   providers=["CPUExecutionProvider"])
    result = []
    for left,right in intervals:
        if right-left<RATE*.50:
            result.append((left,right))
            continue
        for start in range(left,right,16*RATE):
            stop = min(right,start+16*RATE)
            rows = network.run(["output_0"],{"waveform":samples[start:stop]})[0]
            speech = rows[:,labels["Speech"]]
            singing = rows[:,labels["Singing"]]
            music = rows[:,labels["Music"]]
            rejected = ((singing>.32)&(singing>1.25*speech))|((music>.55)&(speech<.16))
            edges = np.flatnonzero(np.diff(np.r_[False,~rejected,False])).reshape(-1,2)
            for a,b in edges:
                lo = start if a==0 else min(stop,start+round((a+.5)*.48*RATE))
                hi = stop if b==len(rows) else min(stop,start+round((b+.5)*.48*RATE))
                if hi<=lo:
                    continue
                if result and lo==result[-1][1]:
                    result[-1] = result[-1][0],hi
                else:
                    result.append((lo,hi))
    return result


def whisper_words(samples, intervals, batch):
    import torch
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    model_dir = MODEL_ROOT/"whisper-base"
    if not (model_dir/"model.bin").is_file():
        raise FileNotFoundError("Run python -m pipeline.fetch_models to provision Whisper")
    if os.name=="nt":
        dll = (Path(torch.__file__).parent/"lib").resolve()
        os.environ["PATH"] = str(dll)+os.pathsep+os.environ.get("PATH","")
    model = WhisperModel(str(model_dir),device="cuda",compute_type="float16",
                         cpu_threads=6,local_files_only=True)
    chunks = []
    for start,end in intervals:
        for a in range(start,end,25*RATE):
            chunks.append(dict(start=a/RATE,end=min(end,a+25*RATE)/RATE))
    segments,_ = BatchedInferencePipeline(model).transcribe(samples,clip_timestamps=chunks,
        vad_filter=False,word_timestamps=True,beam_size=1,batch_size=batch,
        condition_on_previous_text=False)
    return [dict(start=w.start,end=w.end,text=w.word.strip(),confidence=w.probability)
            for segment in segments for w in segment.words or []
            if w.probability>=.25 and w.end>w.start and w.word.strip()]


def transcribe(samples,intervals,folder):
    from .media import read, save

    # The Windows CUDA DLL loader can abort the native extension before
    # Python can catch an exception. Isolate inference from the main pipeline.
    with TemporaryDirectory(dir=folder) as scratch:
        scratch = Path(scratch)
        np.save(scratch/"samples.npy",samples)
        save(scratch/"intervals.json",intervals)
        free = require_free("Whisper CUDA transcription",ANALYSIS_FREE_MIB)
        batch = batch_size(free,12,8192)
        while True:
            result = subprocess.run([sys.executable,"-m","pipeline.vad",str(scratch),str(batch)],
                                    capture_output=True)
            if result.returncode==0:
                return read(scratch/"words.json"),"cuda"
            message = result.stderr.decode(errors="replace").strip()
            if not is_memory_error(message):
                raise HardwareError(f"Whisper CUDA worker failed ({result.returncode}). Check the NVIDIA "
                                    f"driver and run setup.ps1. {message[-1000:]}")
            if batch==1:
                raise InsufficientVRAM("Whisper CUDA transcription",free_memory_mib(),
                                       ANALYSIS_FREE_MIB,allocation_failed=True)
            batch = max(1,batch//2)


def speaker_embeddings(samples, windows):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    root = MODEL_ROOT/"ecapa-voxceleb"
    if not (root/"embedding_model.ckpt").is_file():
        raise FileNotFoundError("Run python -m pipeline.fetch_models to provision ECAPA")
    classifier = EncoderClassifier.from_hparams(source=str(root),savedir=str(root),
                                                 overrides={"pretrained_path":str(root)},
                                                 local_strategy=LocalStrategy.COPY,
                                                 run_opts={"device":"cuda"})
    embeddings = []
    size = batch_size(free_memory_mib(),32,8192)
    with torch.inference_mode():
        for index in range(0,len(windows),size):
            chunk = windows[index:index+size]
            audio = np.stack([np.pad(samples[a:b],(0,19200-(b-a))) for a,b in chunk])
            length = torch.tensor([(b-a)/19200 for a,b in chunk])
            batch = classifier.encode_batch(torch.from_numpy(audio),length)
            embeddings.extend(batch.squeeze(1).float().cpu().numpy())
    return np.asarray(embeddings,dtype=np.float32)


def diarize(samples, intervals, meta, to_frame):
    fps = Fraction(meta["fps"])
    scenes = {}
    for shot in meta["shots"]:
        scene = scenes.setdefault(shot.get("scene_id",0),[shot["start"],shot["end"]+1])
        scene[1] = shot["end"]+1
    windows, runs = [], []
    for scene,(first,stop) in scenes.items():
        low,high = (round((f-meta["first"])*RATE/fps) for f in (first,stop))
        for start,end in intervals:
            a,b = max(start,low),min(end,high)
            if b-a<4000:
                continue
            indices = list(range(a,max(a+1,b-19200+1),6400))
            if indices[-1]+19200<b:
                indices.append(b-19200)
            ranges = [(t,min(b,t+19200)) for t in indices]
            left = len(windows)
            windows.extend(ranges)
            runs.append((scene,a,b,left,len(windows)))
    if not windows:
        return []
    vectors = speaker_embeddings(samples,windows)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-6)
    output = []
    for scene in scenes:
        group = [run for run in runs if run[0]==scene]
        if not group:
            continue
        start,stop = group[0][3],group[-1][4]
        values = vectors[start:stop]
        labels = fcluster(linkage(values,method="average",metric="cosine"),.38,
                          criterion="distance") if len(values)>1 else [1]
        for _,a,b,left,right in group:
            centers = [(x+y)//2 for x,y in windows[left:right]]
            edges = [a,*[(x+y)//2 for x,y in zip(centers,centers[1:])],b]
            for i,(one,two) in enumerate(zip(edges,edges[1:])):
                label = int(labels[left-start+i])
                speaker = f"S{scene}.{label}"
                first,end = to_frame(one),to_frame(two)
                if end<=first:
                    continue
                if output and output[-1]["speaker"]==speaker and output[-1]["end"]==first:
                    output[-1]["end"] = end
                else:
                    members = values[np.asarray(labels)==label]
                    confidence = float(np.clip(np.mean(members@values[left-start+i]),0,1))
                    output.append(dict(start=first,end=end,speaker=speaker,confidence=confidence))
    return output


def speech_analysis(audio, meta, folder):
    samples = audio.astype(np.float32)/32768
    fps,first = Fraction(meta["fps"]),meta["first"]
    end = first+meta["frames"]
    def to_frame(sample):
        return min(end,first+round(Fraction(sample,RATE)*fps))

    detected = speech_intervals(samples)
    intervals = dialogue_intervals(samples,detected)
    rejected = sum(b-a for a,b in detected)-sum(b-a for a,b in intervals)
    if not intervals:
        return dict(vocal_intervals=[],transcript=[],audio_speakers=[],clause_boundaries=[],
                    whisper_device=None,music_rejected_seconds=round(rejected/RATE,3))
    raw,device = transcribe(samples,intervals,folder)
    words = [{**word,"start":to_frame(round(word["start"]*RATE)),
              "end":to_frame(round(word["end"]*RATE))} for word in raw]
    boundaries = {word["end"] for word in words if word["text"].endswith((".","!","?",",",";",":"))}
    for one,two in zip(words,words[1:]):
        if two["start"]-one["end"]>=round(.12*fps):
            boundaries.add((two["start"]+one["end"])//2)
    return dict(vocal_intervals=[[to_frame(a),to_frame(b)] for a,b in intervals],
                transcript=words,audio_speakers=diarize(samples,intervals,meta,to_frame),
                clause_boundaries=sorted(boundaries),whisper_device=device,
                music_rejected_seconds=round(rejected/RATE,3))


def waveform(audio,rate):
    hop = max(1,rate//20)
    count = len(audio)//hop
    if not count:
        return {"hz":20,"peaks":[]}
    blocks = audio[:count*hop].reshape(count,hop,-1)
    low,high = blocks.min(axis=(1,2)),blocks.max(axis=(1,2))
    peaks = np.maximum(-low.astype(np.int32),high)/32768
    return {"hz":20,"peaks":np.round(peaks,4).tolist()}


if __name__=="__main__":
    from .media import read, save

    scratch = Path(sys.argv[1])
    output = whisper_words(np.load(scratch/"samples.npy"),read(scratch/"intervals.json"),int(sys.argv[2]))
    save(scratch/"words.json",output)
