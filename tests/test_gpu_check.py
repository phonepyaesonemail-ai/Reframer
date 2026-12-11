import asyncio
import subprocess
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from pipeline import gpu_check as gpu
from pipeline import vad
from pipeline.media import save


class HardwarePreflight(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.output = stack.enter_context(redirect_stdout(StringIO()))
        self.inspect = stack.enter_context(patch.object(gpu,"inspect_gpu"))
        self.cuda = stack.enter_context(patch.object(gpu,"cuda_smoke"))
        self.nvenc = stack.enter_context(patch.object(gpu,"nvenc_smoke"))
        self.bundle = stack.enter_context(patch.object(gpu,"bundled_tool",return_value=Path("ffmpeg.exe")))
        stack.enter_context(patch.object(gpu,"release_memory"))

    def test_cpu_only_rejection(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
        self.inspect.side_effect = self.inspect_gpu
        with patch.dict("sys.modules",{"torch":torch}),patch.object(gpu,"driver_inventory",return_value={}):
            with self.assertRaisesRegex(gpu.HardwareError,"Unsupported GPU / Hardware Requirements") as error:
                gpu.preflight()
        self.assertIn("No NVIDIA GPU",str(error.exception))
        self.assertIn("Required:",str(error.exception))
        self.cuda.assert_not_called()
        self.nvenc.assert_not_called()

    def test_rejects_old_compute_capability_and_small_vram(self):
        for capability,total in [((6,1),8192),((7,5),4096),((8,6),6144)]:
            with self.subTest(capability=capability,total=total):
                self.inspect.return_value = gpu.GpuInfo("NVIDIA fixture","610.88",capability,total,total)
                with self.assertRaises(gpu.HardwareError) as error:
                    gpu.preflight()
                message = str(error.exception)
                self.assertIn(f"{total:,} MiB total",message)
                self.assertIn("compute capability 7.5 or newer",message)
        self.cuda.assert_not_called()
        self.nvenc.assert_not_called()

    def test_missing_or_broken_nvenc_and_cuda(self):
        self.inspect.return_value = gpu.GpuInfo("RTX fixture","610.88",(8,9),12288,10900)
        self.bundle.return_value = None
        with self.assertRaisesRegex(gpu.HardwareError,"Bundled FFmpeg is missing"):
            gpu.preflight()
        self.bundle.return_value = Path("ffmpeg.exe")
        self.nvenc.side_effect = subprocess.CalledProcessError(1,["ffmpeg"],stderr="No NVENC capable devices")
        with self.assertRaisesRegex(gpu.HardwareError,"No NVENC capable devices"):
            gpu.preflight()
        self.cuda.side_effect = RuntimeError("driver mismatch")
        with self.assertRaisesRegex(gpu.HardwareError,"Live CUDA tensor check failed"):
            gpu.preflight()
        self.nvenc.assert_called_once_with(Path("ffmpeg.exe"))

    def test_valid_gpu_with_insufficient_free_memory(self):
        self.inspect.return_value = gpu.GpuInfo("RTX fixture","610.88",(8,6),8192,6059)
        with self.assertRaisesRegex(gpu.InsufficientVRAM,"6,059 MiB free.*6,656 MiB free") as error:
            gpu.preflight("Qwen3-VL-8B-Instruct",gpu.DIRECTOR_FREE_MIB)
        self.assertIn("Close other GPU-heavy apps",str(error.exception))
        self.cuda.assert_not_called()
        self.nvenc.assert_not_called()

    def test_8_gib_and_12_gib_run_both_live_probes(self):
        for info in (gpu.GpuInfo("RTX 2060 Super","610.88",(7,5),8186,7168),
                     gpu.GpuInfo("RTX 4070","610.88",(8,9),12288,10900)):
            with self.subTest(gpu=info.name):
                self.inspect.return_value = info
                self.assertEqual(gpu.preflight("Qwen3-VL-8B-Instruct",gpu.DIRECTOR_FREE_MIB),info)
                self.assertIn(info.summary(),self.output.getvalue())
        self.assertEqual(self.cuda.call_count,2)
        self.assertEqual(self.nvenc.call_count,2)

    def test_python_range(self):
        for version in [(3,11,9),(3,12,10)]:
            with patch.object(gpu.sys,"version_info",version):
                gpu.check_python()

    def test_rtx_generations_use_compatible_director_cuda_builds(self):
        for capability,version in [((7,5),"12.4"),((8,6),"12.4"),((8,9),"12.4"),((12,0),"13.5")]:
            torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=Mock(return_value=capability)))
            with self.subTest(capability=capability),patch.dict("sys.modules",{"torch":torch}):
                self.assertEqual(gpu.director_cuda_version(),version)
        with patch.object(gpu.sys,"version_info",(3,14,0)):
            with self.assertRaisesRegex(gpu.HardwareError,"Unsupported Python 3.14.0.*3.11 or 3.12"):
                gpu.check_python()

    # Save the live inspection function before setUp replaces it.
    inspect_gpu = staticmethod(gpu.inspect_gpu)


class StrictInference(unittest.TestCase):
    def setUp(self):
        root = Path("work/checks")
        root.mkdir(parents=True,exist_ok=True)
        self.work = Path(self.enterContext(TemporaryDirectory(dir=root)))

    def test_whisper_profiles_change_only_cuda_batch_size(self):
        words = [{"text":"Same words", "start":.5, "end":1.5}]
        batches = []

        def worker(args, **_):
            batches.append(int(args[-1]))
            save(Path(args[-2])/"words.json",words)
            return SimpleNamespace(returncode=0)

        with patch.object(vad.subprocess,"run",side_effect=worker):
            for free in (7168,10900):
                with patch.object(vad,"require_free",return_value=free):
                    self.assertEqual(vad.transcribe(np.zeros(32000),[(0,32000)],self.work),(words,"cuda"))
        self.assertEqual(batches,[10,12])
        self.assertEqual([gpu.batch_size(free,16,8192) for free in (7168,10900)],[14,16])

    def test_whisper_allocation_retries_stay_on_cuda_and_then_fail(self):
        failure = SimpleNamespace(returncode=1,stderr=b"CUDA failed: out of memory")
        with (patch.object(vad,"require_free",return_value=7168),
              patch.object(vad,"free_memory_mib",return_value=7168),
              patch.object(vad.subprocess,"run",return_value=failure) as worker):
            with self.assertRaisesRegex(gpu.InsufficientVRAM,"Whisper CUDA"):
                vad.transcribe(np.zeros(1),[],self.work)
        self.assertEqual([int(call.args[0][-1]) for call in worker.call_args_list],[10,5,2,1])

    def test_qwen_startup_oom_blocks_inference_without_cpu_offload(self):
        from pipeline import director

        files = {name:self.work/name for name in ("SIGNED_SERVER","MODEL","PROJECTOR")}
        for file in files.values():
            file.touch()

        def process(args, **kwargs):
            self.assertEqual(args[args.index("-ngl")+1],"99")
            self.assertEqual(args[args.index("--fit")+1],"off")
            self.assertEqual(args[args.index("-c")+1],"4096")
            self.assertEqual(args[args.index("--device")+1],"CUDA0")
            self.assertIn("--mmproj-offload",args)
            kwargs["stdout"].write(b"CUDA error: out of memory")
            kwargs["stdout"].flush()
            return Mock(poll=Mock(return_value=1))

        with (patch.multiple(director,**files),patch.object(director,"require_free",return_value=7168),
              patch.object(director,"director_cuda_version",return_value="12.4"),
              patch.object(director,"release_memory"),patch.dict(director.os.environ,{"REFRAMER_DIRECTOR_PARALLEL":"1"}),
              patch.object(director.subprocess,"Popen",side_effect=process) as spawn):
            with self.assertRaisesRegex(gpu.InsufficientVRAM,"Qwen3-VL-8B-Instruct.*7,168 MiB.*6,656 MiB"):
                with director.local_server(self.work/"director.log",None,director.MODEL_NAME):
                    self.fail("Inference must not run without Qwen")
        spawn.assert_called_once()

    def test_blackwell_runtime_provisioning_uses_matching_windows_assets(self):
        from pipeline import fetch_models

        runtime = self.work/"runtime"
        with (patch.object(fetch_models,"RUNTIME",runtime),patch.object(fetch_models,"provision_ffmpeg"),
              patch.object(fetch_models,"director_cuda_version",return_value="13.5"),
              patch.object(fetch_models.sys,"platform","win32"),
              patch.object(fetch_models.subprocess,"run"),patch.object(fetch_models,"fetch_zip") as fetch):
            fetch_models.provision_runtime()
        bundle = runtime/"llama-cuda-13.5"
        self.assertEqual([(url.rsplit("/",1)[1],folder) for (url,folder,_),_ in fetch.call_args_list],
                         [("llama-b12974-bin-win-cuda-13.5-x64.zip",bundle),
                          ("cudart-llama-bin-win-cuda-13.5-x64.zip",bundle)])

    def test_studio_blocks_projects_and_exposes_hardware_banner(self):
        from studio import server

        error = gpu.unsupported("Upgrade the NVIDIA GPU.","A <6 GiB> board")
        with (patch.object(server,"preflight",side_effect=error),
              patch.object(server,"StudioProject") as project,redirect_stdout(StringIO())):
            app = server.create_app(self.work/"missing_plan.json")
        project.assert_not_called()
        route = next(route for route in app.routes if route.path=="/{path:path}")
        page = asyncio.run(route.endpoint(""))
        api = asyncio.run(route.endpoint("api/project"))
        self.assertEqual((page.status_code,api.status_code),(503,503))
        self.assertIn(b"role=\"alert\"",page.body)
        self.assertIn(b"&lt;6 GiB&gt;",page.body)
        self.assertIn(b"Unsupported GPU / Hardware Requirements",api.body)

    def test_cli_rejection_stops_before_the_pipeline(self):
        import cli

        error = gpu.unsupported("A CUDA GPU is required.","CPU only")
        with (patch.object(cli.sys,"argv",["cli.py","--input",str(self.work/"source.mp4")]),
              patch.object(cli,"inputs",return_value=[self.work/"source.mp4"]),
              patch.object(cli,"preflight",side_effect=error),patch.object(cli,"run") as run):
            with self.assertRaisesRegex(gpu.HardwareError,"CPU only"):
                cli.main()
        run.assert_not_called()


if __name__=="__main__":
    unittest.main()
