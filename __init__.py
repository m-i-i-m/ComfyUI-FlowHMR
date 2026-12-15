"""Body motion capture nodes.

Weights are never downloaded. Place them in ``models/motion_capture`` or in any
path mapped to the ``motion_capture`` key in ``extra_model_paths.yaml``.
"""

import os

import folder_paths

from .nodes import MODEL_FOLDER, comfy_entrypoint

folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER))

__all__ = ["comfy_entrypoint"]
