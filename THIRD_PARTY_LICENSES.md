# Third-Party Licenses

Reframer source code is licensed under GNU AGPL-3.0 only (`AGPL-3.0-only`), compatible with the AGPL-3.0 terms for Ultralytics YOLO11. Each third-party component and model retains its upstream license. [Reframer license](LICENSE) · [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)

## Non-commercial model weights

`setup.ps1` downloads pretrained weights under separate terms. The default setup is intended for personal, educational, and non-commercial open-source use within the upstream terms, including InsightFace's restriction to non-commercial research.

| Component | Terms | Upstream notice |
| --- | --- | --- |
| Meta CoTracker3 | CC BY-NC 4.0 for the upstream code and pretrained weights. Non-commercial use only. | [Code license](https://github.com/facebookresearch/co-tracker/blob/main/LICENSE.md) · [Model card](https://huggingface.co/facebook/cotracker3) |
| InsightFace `buffalo_l` | The pretrained model pack is limited to non-commercial research. | [Model terms](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md#model-licenses) |

For commercial deployment, replace the restricted weights and any associated non-commercial code with commercially licensed alternatives, or obtain separate commercial licenses from the rights holders. Review the terms for all components and models you deploy.

## Other key components

| Component | License | Upstream notice |
| --- | --- | --- |
| Ultralytics YOLO11 | GNU AGPL-3.0 | [License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| Qwen3-VL-8B-Instruct GGUF and vision projector | Apache 2.0 | [Model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) · [License text](https://www.apache.org/licenses/LICENSE-2.0) |
| llama.cpp | MIT | [License](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| OpenAI Whisper code and weights / faster-whisper | MIT | [Whisper license](https://github.com/openai/whisper/blob/main/LICENSE) · [faster-whisper license](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE) |
| PyTorch | BSD-3-Clause | [License](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| FFmpeg | LGPL or GPL, depending on the build and enabled components | [Licensing terms](https://ffmpeg.org/legal.html) |
