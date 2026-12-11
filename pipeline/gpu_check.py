"""CUDA and NVENC admission checks shared by setup, the CLI, and Studio."""
import csv
import gc
import platform
import struct
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass

from .media import bundled_tool

MIB = 1024**2
MIN_CAPABILITY = (7, 5)
MIN_TOTAL_MIB = 8192
RECOMMENDED_MIB = 12288
# The driver can report slightly less than the nominal board capacity.
DRIVER_RESERVED_MIB = 16
STARTUP_FREE_MIB = 1024
ANALYSIS_FREE_MIB = 3072
TRACKING_FREE_MIB = 2048
EXPORT_FREE_MIB = 1024
DIRECTOR_FREE_MIB = 6656
DIRECTOR_EXTRA_SLOT_MIB = 768

REQUIREMENTS = ("NVIDIA CUDA GPU with compute capability 7.5 or newer, "
                f"{MIN_TOTAL_MIB//1024} GiB dedicated VRAM ({RECOMMENDED_MIB//1024} GiB or more recommended), "
                "and working H.264 NVENC "
                "in Reframer's bundled FFmpeg.")


class HardwareError(RuntimeError):
    """A hardware or GPU runtime requirement could not be met."""


class InsufficientVRAM(HardwareError):
    def __init__(self, stage, free_mib, required_mib, *, allocation_failed=False):
        message = (f"Insufficient free GPU memory for {stage}. "
                   f"Detected {free_mib:,} MiB free. Required minimum {required_mib:,} MiB free.")
        if allocation_failed:
            message += " The GPU allocator ran out of memory during this operation."
        super().__init__(message + " Close other GPU-heavy apps and retry.")


@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver: str
    capability: tuple[int, int]
    total_mib: int
    free_mib: int

    def summary(self):
        major, minor = self.capability
        return (f"{self.name} | NVIDIA driver {self.driver} | compute capability {major}.{minor} | "
                f"VRAM {self.total_mib:,} MiB total, {self.free_mib:,} MiB free")


def check_python():
    if (sys.version_info[:2] not in {(3, 11), (3, 12)} or
            sys.implementation.name != "cpython" or struct.calcsize("P") != 8 or
            (sys.platform=="win32" and platform.machine().lower() not in {"amd64","x86_64"})):
        found = ".".join(map(str,sys.version_info[:3]))
        raise HardwareError(f"Unsupported Python {found}. Reframer requires x64 CPython 3.11 "
                            "or 3.12 for its pinned Windows CUDA packages. If .venv uses a different "
                            "version, move it aside and run setup.ps1 -Python <path-to-supported-python>.")


def command(args):
    return subprocess.run(args,capture_output=True,text=True,encoding="utf-8",errors="replace",
                          timeout=20,check=True).stdout


def driver_inventory():
    try:
        output = command(["nvidia-smi","--query-gpu=uuid,name,driver_version,compute_cap,memory.total,memory.free",
                          "--format=csv,noheader,nounits"])
    except (OSError,subprocess.SubprocessError):
        return {}
    return {row[0].strip().removeprefix("GPU-").lower(): tuple(value.strip() for value in row[1:])
            for row in csv.reader(output.splitlines()) if len(row)==6}


def unsupported(message, detected):
    return HardwareError(f"Unsupported GPU / Hardware Requirements\nDetected: {detected}\n"
                         f"Required: {REQUIREMENTS}\n{message}")


def inventory_summary(inventory):
    detected = "; ".join(f"{name} | NVIDIA driver {driver} | compute capability {capability} | "
                         f"VRAM {total} MiB total, {free} MiB free"
                         for name,driver,capability,total,free in inventory.values())
    return detected or "No NVIDIA GPU or driver reported by nvidia-smi."


def meets_spec(capability, total_mib):
    return capability>=MIN_CAPABILITY and total_mib>=MIN_TOTAL_MIB-DRIVER_RESERVED_MIB


def check_driver_boards():
    """Reject hosts without an eligible board before setup downloads PyTorch."""
    inventory = driver_inventory()
    for _,_,capability,total,_ in inventory.values():
        try:
            compute = tuple(map(int,capability.split(".")))
            if len(compute)==2 and meets_spec(compute,int(total)):
                return
        except ValueError:
            continue
    raise unsupported("No eligible board reported by the NVIDIA driver. Check the GPU and update its driver.",
                      inventory_summary(inventory))


def inspect_gpu():
    inventory = driver_inventory()
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA-enabled PyTorch could not initialize an NVIDIA GPU.")
        device = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
    except (ImportError,OSError,RuntimeError) as exc:
        raise unsupported(f"CUDA initialization failed. Install a current NVIDIA driver and run setup.ps1. {exc}",
                          inventory_summary(inventory)) from exc
    uuid = str(device.uuid).lower().removeprefix("gpu-")
    driver = inventory.get(uuid,("","unavailable"))[1]
    gpu = GpuInfo(device.name,driver,(device.major,device.minor),total//MIB,free//MIB)
    if driver=="unavailable":
        raise unsupported("nvidia-smi could not identify the active CUDA device and its driver.",
                          gpu.summary())
    return gpu


def require_free(stage, required_mib, *, free_mib=None):
    if free_mib is None:
        free_mib = free_memory_mib()
    if free_mib<required_mib:
        raise InsufficientVRAM(stage,free_mib,required_mib)
    return free_mib


def free_memory_mib():
    import torch

    return torch.cuda.mem_get_info(0)[0]//MIB


def director_cuda_version():
    import torch

    return "13.5" if torch.cuda.get_device_capability(0)>=(10,0) else "12.4"


def release_memory():
    import torch

    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def cuda_smoke():
    import torch

    with torch.inference_mode():
        value = torch.arange(4,device="cuda:0",dtype=torch.float32)
        result = (value*value).sum().item()
        torch.cuda.synchronize(0)
    if result!=14:
        raise RuntimeError(f"CUDA returned {result}, expected 14.")


def nvenc_smoke(ffmpeg):
    command([str(ffmpeg),"-nostdin","-hide_banner","-loglevel","error","-f","lavfi","-i",
             "color=size=1080x1920:rate=30","-frames:v","2","-c:v","h264_nvenc",
             "-gpu","0","-preset","p6","-rc","vbr","-cq","18","-pix_fmt","yuv420p",
             "-f","null","-"])


def preflight(stage="startup", required_mib=STARTUP_FREE_MIB):
    check_python()
    gpu = inspect_gpu()
    print(f"GPU preflight: {gpu.summary()}",flush=True)
    if not meets_spec(gpu.capability,gpu.total_mib):
        raise unsupported("The selected GPU is below the minimum hardware specification.",gpu.summary())
    require_free(stage,required_mib,free_mib=gpu.free_mib)
    try:
        cuda_smoke()
        release_memory()
    except (OSError,RuntimeError) as exc:
        raise unsupported(f"Live CUDA tensor check failed. Update the NVIDIA driver. {exc}",
                          gpu.summary()) from exc
    ffmpeg = bundled_tool("ffmpeg")
    if ffmpeg is None:
        raise unsupported("Bundled FFmpeg is missing. Run setup.ps1 to install it.",gpu.summary())
    try:
        nvenc_smoke(ffmpeg)
    except (OSError,subprocess.SubprocessError) as exc:
        details = (getattr(exc,"stderr",None) or str(exc)).strip()
        if is_memory_error(details):
            raise InsufficientVRAM("the H.264 NVENC probe",free_memory_mib(),
                                   required_mib,allocation_failed=True) from exc
        raise unsupported(f"Live H.264 NVENC encode failed. Update the NVIDIA driver and close "
                          f"other encoding apps. {details}",gpu.summary()) from exc
    print("Live CUDA tensor and bundled H.264 NVENC encode checks passed.",flush=True)
    return gpu


def batch_size(free_mib, maximum, full_batch_mib, minimum=1):
    """Choose a smaller forward pass while keeping the same model inputs."""
    return max(minimum,min(maximum,maximum*free_mib//full_batch_mib))


def is_memory_error(error):
    message = str(error).lower()
    return any(term in message for term in (
        "out of memory","cuda_error_out_of_memory","failed to allocate","unable to allocate",
        "cublas_status_alloc_failed","cudnn_status_alloc_failed"))


@contextmanager
def gpu_stage(stage, required_mib):
    release_memory()
    free = require_free(stage,required_mib)
    try:
        yield
    except RuntimeError as exc:
        if not isinstance(exc,HardwareError) and is_memory_error(exc):
            raise InsufficientVRAM(stage,free,required_mib,allocation_failed=True) from exc
        raise
    finally:
        release_memory()


if __name__=="__main__":
    try:
        if sys.argv[1:]==["--python-only"]:
            check_python()
        elif sys.argv[1:]==["--driver-only"]:
            check_python()
            check_driver_boards()
        elif not sys.argv[1:]:
            preflight()
        else:
            raise SystemExit("Usage: python -m pipeline.gpu_check [--python-only | --driver-only]")
    except HardwareError as exc:
        raise SystemExit(str(exc)) from None
