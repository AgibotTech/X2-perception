# Licenses and Authorization Scope

**English** | [简体中文](LICENSES-cn.md)

This file is the licensing entry point for the perception module. It records the current declarations of each component and where the original texts live; it does not grant a unified license for the whole module. For dependency and bundled-material details, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The root [LICENSE](LICENSE) applies Mulan PSL v2 **only to original AgiBot code and documentation**. FFS native code,
Patchwork++, LiteAnyStereoV2, Ultralytics YOLO, and other third-party parts keep their own licenses. The root LICENSE
does not resolve the open items below and does not relicense third-party code.

## Original code and documentation

The external authorization of the original parts is still to be confirmed. The package field of `open_perception_msgs` is `Proprietary`; the package field of `open_perception_bringup` points to the third-party notices. Keep these existing fields; do not read a third-party declaration as a license for the whole package.

## Third-party code, models, and engines

| Scope | Current record | To confirm before publication |
|---|---|---|
| Fast-FoundationStereo native inference code | Section 3.3 of the NVIDIA license limits the Work and its derivatives to non-commercial research use. When redistributing the Work, attach the full license and keep the original notices. | [native/LICENSE.txt](native/LICENSE.txt) |
| FFS dual engines: `feature_runner_fp16.engine`, `post_runner_fp16.engine` | The engine report records weight fingerprints and export information; it is not proof of authorization. | Whether the original weights fall under the license above, and whether the exported engines may be redistributed with the SDK, remain to be confirmed. |
| LiteAnyStereoV2 LAS2-H model and weights: `las2_h_fp16.engine`, `las2h_manifest.json` | MIT, Copyright (c) 2025 Junpeng Jing. Upstream `TomTomTommi/LiteAnyStereo` commit `8c97bd4c4da3712c2ac60003a23201dfdb5935f4`; weights `LAS2_H.pth` from Hugging Face `tomtomtommi/LiteAnyStereoV2`, also MIT. The weight SHA256 matches `las2h_manifest.json`. | Confirm the bundled engine's redistribution complies with the MIT terms and keep the copyright notice. |
| Patchwork++ ground segmentation source | BSD-2-Clause text; keep the original copyright and license notice. | Distinguish upstream source from other code in this module; do not extend this license to the whole module. |
| Ultralytics runtime package and YOLO model assets | The runtime package records GNU AGPL v3; the bundled `.pt`, `.onnx`, and `.engine` files are described in the model README. | Verify the source and applicable authorization of each weight, and the corresponding source-code obligations under the actual distribution model; attaching the license text alone does not satisfy those obligations. |

## Runtime dependencies and delivery

Python dependencies keep the license and metadata of the actual wheel versions; ROS, CUDA, TensorRT, and similar components follow their own terms, as described in the runtime environment documentation. Before publishing the source, an install package, or a container image, check separately the assets, licenses, copyrights, and applicable notices actually contained in each. Keep the location and content of the original licenses; do not assume additional authorization from a model format conversion.

This file records existing materials and open items; it does not mean a publication review has been completed. GitHub may not recognize the mixed licensing description as any single standard license.
