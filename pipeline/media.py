import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

def bundled_tool(name):
    bundles = sorted(Path("third_party/runtime/ffmpeg").glob(f"*/bin/{name}.exe"))
    return bundles[0] if bundles else None


def tool(name):
    bundle = bundled_tool(name)
    return str(bundle) if bundle else shutil.which(name) or name


def ff(args, **kwargs):
    kwargs.setdefault("stdout",subprocess.DEVNULL)
    return subprocess.run([tool("ffmpeg"), "-nostdin", "-hide_banner", "-y", *map(str, args)],
                          check=True, **kwargs)


def streams(path):
    result = subprocess.check_output([tool("ffprobe"), "-v", "error", "-show_streams",
                                      "-of", "json", str(path)])
    return json.loads(result)["streams"]


def duration_seconds(path):
    return subprocess.check_output([tool("ffprobe"),"-v","error","-show_entries","format=duration",
                                    "-of","default=nw=1:nk=1",str(path)],text=True).strip()


@contextmanager
def gpu_samples(work, *, append=False, filename="gpu_samples_v6.csv"):
    with (work/filename).open("ab" if append else "wb") as out:
        monitor = subprocess.Popen(["nvidia-smi","--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits","-lms","250"],stdout=out,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        try:
            yield
        finally:
            monitor.terminate()
            monitor.wait()


def peak_device(work, *, filename="gpu_samples_v6.csv"):
    rows = [line.split(",") for line in (work/filename).read_text().splitlines()]
    return max((int(row[0]) for row in rows if row[0].strip().isdigit()),default=0)


def seconds(frame, fps):
    return f"{float(frame / Fraction(fps)):.9f}"


def save(path, data):
    temporary = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False,
                                            encoding="utf-8")
    try:
        with temporary as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
