"""Choose a stereo backend without importing CUDA or loading unused engines.

The two backends share camera geometry, GPU clouds and mapping. Engine manifests
and runtime IO checks remain specific to the selected model.
"""

import importlib.util
from pathlib import Path

BACKENDS = {"ffs": "ffs_predictor.py", "las": "las_predictor.py"}


class StereoTrtPredictor:
    """Construct the selected FFS or LAS2-H adapter; FFS is the default."""

    def __new__(cls, root, *, model="ffs", **options):
        if model not in BACKENDS:
            raise ValueError(f"Unknown stereo model {model!r}; choose 'ffs' or 'las'")
        path = Path(__file__).resolve().with_name(BACKENDS[model])
        spec = importlib.util.spec_from_file_location(f"perception_{model}_predictor", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.StereoTrtPredictor(root, **options)
