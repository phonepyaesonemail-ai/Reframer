"""Provision all external weights, third-party repos, and runtimes inside the repository."""
import argparse
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .gpu_check import director_cuda_version
from .media import bundled_tool

ROOT = Path("third_party/models")
RUNTIME = Path("third_party/runtime")
YOLO = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
LLAMA_BASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12974/"


def llama_bundle(version):
    return RUNTIME / ("llama" if version=="12.4" else f"llama-cuda-{version}")


def fetch(url, destination):
    """Download a file atomically if it is not already present."""
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    req = Request(url, headers={"User-Agent": "Reframer/6.2"})
    with urlopen(req, timeout=180) as response, partial.open("wb") as out:
        copyfileobj(response, out)
    partial.replace(destination)


def fetch_zip(url, destination_dir, archive_path):
    """Download and extract a zip archive into destination_dir."""
    fetch(url, archive_path)
    destination_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as package:
        package.extractall(destination_dir)


def provision_models(*, skip_vlm=False, skip_cotracker=False):
    """Download all local model weights expected by the v6 pipeline."""
    from huggingface_hub import hf_hub_download, snapshot_download

    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "whisper-base/model.bin").is_file():
        snapshot_download("Systran/faster-whisper-base", local_dir=ROOT / "whisper-base",
                          revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
                          allow_patterns=["*.json", "*.txt", "model.bin"])
    if not (ROOT / "ecapa-voxceleb/embedding_model.ckpt").is_file():
        snapshot_download("speechbrain/spkrec-ecapa-voxceleb", local_dir=ROOT / "ecapa-voxceleb",
                          revision="0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
                          allow_patterns=["*.ckpt", "hyperparams.yaml", "label_encoder.txt"])
    if not (ROOT / "yamnet/yamnet.onnx").is_file():
        snapshot_download("mydubber-org/yamnet-onnx", local_dir=ROOT / "yamnet",
                          revision="fc1697c7001385c7aead5a7411cf0474a4812a5d",
                          allow_patterns=["yamnet.onnx", "yamnet_class_map.csv"])
    if not (ROOT / "depth-v2-small/model.safetensors").is_file():
        snapshot_download("depth-anything/Depth-Anything-V2-Small-hf",
                          local_dir=ROOT / "depth-v2-small",
                          allow_patterns=["*.json", "*.safetensors"])

    arcface = ROOT / "w600k_r50.onnx"
    if not arcface.is_file():
        archive = ROOT / "buffalo_l.zip"
        fetch("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", archive)
        with ZipFile(archive) as package:
            member = next(name for name in package.namelist() if Path(name).name == arcface.name)
            partial = arcface.with_suffix(".part")
            with package.open(member) as source, partial.open("wb") as output:
                copyfileobj(source, output)
        partial.replace(arcface)

    for name in ("yolo11n.pt", "yolo11n-seg.pt", "yolo11n-pose.pt", "yolo11m-pose.pt"):
        fetch(YOLO + name, ROOT / name)
    fetch("https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.pt",
          ROOT / "yolov8n-face.pt")
    fetch("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
          ROOT / "yunet.onnx")
    fetch("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
          ROOT / "demucs/955717e8-8726e21a.th")

    if not skip_vlm:
        qwen_dir = ROOT / "qwen3-vl"
        qwen_dir.mkdir(parents=True, exist_ok=True)
        model_path = qwen_dir / "model-Q4_K_M.gguf"
        if not model_path.is_file():
            downloaded = Path(hf_hub_download("Qwen/Qwen3-VL-8B-Instruct-GGUF",
                                              "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                                              local_dir=qwen_dir))
            if downloaded != model_path:
                downloaded.replace(model_path)
        proj_path = qwen_dir / "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
        if not proj_path.is_file():
            hf_hub_download("Qwen/Qwen3-VL-8B-Instruct-GGUF",
                            "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
                            local_dir=qwen_dir)

    if not skip_cotracker:
        import torch

        hub_dir = ROOT / "torch-cache/hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(hub_dir))
        if not (hub_dir / "facebookresearch_co-tracker_main").is_dir():
            torch.hub.load("facebookresearch/co-tracker", "cotracker3_online", trust_repo=True)


def provision_ffmpeg():
    if sys.platform=="win32" and not (bundled_tool("ffmpeg") and bundled_tool("ffprobe")):
        fetch_zip("https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
                  RUNTIME / "ffmpeg", RUNTIME / "ffmpeg.zip")


def provision_runtime():
    """Clone LR-ASD and provision local CUDA runtime tools on Windows."""
    provision_ffmpeg()
    lr_asd = Path("third_party/LR-ASD")
    if not lr_asd.is_dir():
        subprocess.run(["git", "clone", "https://github.com/Junhua-Liao/LR-ASD.git", str(lr_asd)],
                       check=True)

    if sys.platform=="win32":
        version = director_cuda_version()
        llama_dir = llama_bundle(version)
        if not any(llama_dir.rglob("llama-server.exe")):
            archive = f"llama-b12974-bin-win-cuda-{version}-x64.zip"
            fetch_zip(LLAMA_BASE+archive,llama_dir,llama_dir/archive)
        if not any(llama_dir.rglob(f"cublas64_{version.split('.')[0]}.dll")):
            archive = f"cudart-llama-bin-win-cuda-{version}-x64.zip"
            fetch_zip(LLAMA_BASE+archive,llama_dir,llama_dir/archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-runtime", action="store_true",
                        help="Install the isolated CUDA ONNX Runtime used by ArcFace")
    parser.add_argument("--with-runtime", action="store_true",
                        help="Also clone LR-ASD and provision Windows FFmpeg / llama-server binaries")
    parser.add_argument("--ffmpeg-only", action="store_true",
                        help="Provision bundled FFmpeg for the hardware preflight and exit")
    parser.add_argument("--skip-vlm", action="store_true",
                        help="Skip downloading Qwen3-VL-8B GGUF weights (use --director-endpoint)")
    parser.add_argument("--skip-cotracker", action="store_true",
                        help="Skip pre-caching CoTracker3 weights in torch-cache")
    options = parser.parse_args()

    if options.ffmpeg_only:
        provision_ffmpeg()
        return

    provision_models(skip_vlm=options.skip_vlm, skip_cotracker=options.skip_cotracker)
    if options.with_runtime:
        provision_runtime()
    if options.cuda_runtime:
        ort_dir = RUNTIME / "ort-gpu"
        if not (ort_dir / "onnxruntime").is_dir():
            subprocess.run([sys.executable, "-m", "pip", "--cache-dir",
                            str(RUNTIME / "pip-cache"), "install", "--target", str(ort_dir),
                            "--no-deps", "onnxruntime-gpu==1.22.0"], check=True)


if __name__ == "__main__":
    main()
