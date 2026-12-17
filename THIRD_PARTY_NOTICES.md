# Third-party components and licenses

**English** | [简体中文](THIRD_PARTY_NOTICES-cn.md)

This module bundles source code, models, and runtime libraries under multiple licenses. This file grants no unified license for the whole module and does not replace the full license of any component.
Authorization scope and pre-publication items are in [LICENSES.md](LICENSES.md).

| Component | Location | License record | Upstream |
|---|---|---|---|
| Fast-FoundationStereo native inference code | `native/` | [NVIDIA license](native/LICENSE.txt); Section 3.3 restricts use to non-commercial research | <https://github.com/NVlabs/Fast-FoundationStereo> |
| FFS dual engines | `engines/feature_runner_fp16.engine`, `engines/post_runner_fp16.engine` | Exported from FFS weights; configuration and weight fingerprints are in [engine_report.json](engines/engine_report.json). Converting the format grants no additional usage rights | <https://github.com/NVlabs/Fast-FoundationStereo> |
| LiteAnyStereoV2 LAS2-H model and weights | `engines/las2_h_fp16.engine`, `engines/las2h_manifest.json` | [MIT](licenses/LiteAnyStereoV2-LICENSE), Copyright (c) 2025 Junpeng Jing. Upstream commit `8c97bd4c4da3712c2ac60003a23201dfdb5935f4`; weights `LAS2_H.pth` from Hugging Face (also MIT). Its SHA256 matches `weight_sha256` in `las2h_manifest.json` | <https://github.com/TomTomTommi/LiteAnyStereo>, <https://huggingface.co/tomtomtommi/LiteAnyStereoV2> |
| Patchwork++ ground segmentation | `ground/cpp/` | [BSD 2-Clause](ground/LICENSE), retaining the KAIST Urban Robotics Lab copyright notice | <https://github.com/url-kaist/patchwork-plusplus> |
| Ultralytics YOLO | `models/` and the `ultralytics` package installed in the container | The runtime ships with [GNU AGPL v3](models/LICENSE); separately obtained licenses follow their own terms | <https://github.com/ultralytics/ultralytics> |
| PyTorch, torchvision, lap, and Python dependencies | Public packages listed in `runtime/requirements.txt` | Installed to `/opt/open_perception/site-packages`; each package keeps its `*.dist-info`, license, and metadata in the wheel | <https://pypi.org/>, <https://docs.ultralytics.com/guides/nvidia-jetson/> |
| ROS, CUDA, TensorRT, and system libraries | Host mounts or the container base environment | Used under each component's and the base environment's terms; this module does not relicense them | <https://www.ros.org/>, <https://developer.nvidia.com/> |

Keep the provenance, distribution rights, and applicable licenses of models and runtime libraries with the delivered materials. This repository ships no additional NVIDIA commercial license and no Ultralytics enterprise license.

The container build script downloads GPU Python dependencies from public sources; versions and SHA256 values are in `runtime/requirements.txt`. The cuDSS and CUPTI runtime libraries come from NVIDIA-published Python wheels and follow their packaged licenses.

## Development tools and license review

Black, cmakelang, and pycodestyle in `requirements-dev.txt` are development format checkers, not inference runtime dependencies. The GPL-3.0-only obligations of cmakelang 0.6.13 depend on how the tool itself is distributed; using it to format source code does not put that source under the same license. Check whether a distributed development image or tool bundle includes these tools.

Non-commercial use does not replace component license requirements. Free distribution of SDKs, containers, or binaries still requires checking their distribution terms. Network interaction with a modified AGPL program can trigger source-offer obligations. The FFS non-commercial research restriction is separate from AGPL/GPL source obligations.

`LicenseRef-scancode-proprietary-license` is a scanner classification, not a TensorRT license. Consult the NVIDIA agreement and redistributable component list for the installed version. The MIT/MPL file coverage for `tqdm` and the identity and license of ROS `launch` versus the same-named PyPI package still need verification against the actual package metadata; scanner names alone do not establish licensing.

Distributions should retain applicable upstream copyrights, licenses, and provenance notices for packages such as numpy, packaging, and tqdm. Preserving wheel metadata does not by itself verify the final distribution. See the [dependency security review](DEPENDENCY_SECURITY.md) for evidence and remediation status.
