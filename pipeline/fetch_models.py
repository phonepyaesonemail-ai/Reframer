"""Provision the additional Full v6 model weights inside the repository."""
import argparse
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import snapshot_download

ROOT = Path("third_party/models")
YOLO = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"


def fetch(url, destination):
    if destination.is_file():
        return
    partial = destination.with_suffix(destination.suffix+".part")
    with urlopen(url,timeout=90) as response,partial.open("wb") as out:
        copyfileobj(response,out)
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-runtime",action="store_true",
                        help="Install the isolated CUDA ONNX Runtime used by ArcFace")
    options = parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    snapshot_download("Systran/faster-whisper-base",local_dir=ROOT/"whisper-base",
                      revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
                      allow_patterns=["*.json","*.txt","model.bin"])
    snapshot_download("speechbrain/spkrec-ecapa-voxceleb",local_dir=ROOT/"ecapa-voxceleb",
                      revision="0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
                      allow_patterns=["*.ckpt","hyperparams.yaml","label_encoder.txt"])
    snapshot_download("mydubber-org/yamnet-onnx",local_dir=ROOT/"yamnet",
                      revision="fc1697c7001385c7aead5a7411cf0474a4812a5d",
                      allow_patterns=["yamnet.onnx","yamnet_class_map.csv"])
    model = ROOT/"w600k_r50.onnx"
    if not model.is_file():
        archive = ROOT/"buffalo_l.zip"
        fetch("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",archive)
        with ZipFile(archive) as package:
            member = next(name for name in package.namelist() if Path(name).name==model.name)
            partial = model.with_suffix(".part")
            with package.open(member) as source,partial.open("wb") as output:
                copyfileobj(source,output)
        partial.replace(model)
    for name in ("yolo11n-seg.pt","yolo11m-pose.pt"):
        fetch(YOLO+name,ROOT/name)
    if options.cuda_runtime:
        subprocess.run([sys.executable,"-m","pip","--cache-dir","third_party/runtime/pip-cache","install",
                        "--target","third_party/runtime/ort-gpu","--no-deps","onnxruntime-gpu==1.22.0"],
                       check=True)


if __name__=="__main__":
    main()
