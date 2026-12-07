import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

def tool(name):
    bundles = sorted(Path("third_party/runtime/ffmpeg").glob(f"*/bin/{name}.exe"))
    return str(bundles[0]) if bundles else shutil.which(name) or name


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
