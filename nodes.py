"""Node definitions (schema and wiring only; algorithms live in the domain modules)."""

from typing_extensions import override

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .motion_network import load_body_motion

MODEL_FOLDER = "motion_capture"

BodyMotionModel = io.Custom("BODY_MOTION_MODEL")


class BodyMotion_Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_Loader",
            display_name="Load Body Motion Model",
            category="model/loaders",
            description="Loads a body motion model from models/motion_capture (or a mapped extra path).",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list(MODEL_FOLDER),
                    tooltip="body_motion is the recommended model; body_motion_pretrain is the pretraining checkpoint.",
                ),
            ],
            outputs=[BodyMotionModel.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise(MODEL_FOLDER, model_name)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        return io.NodeOutput(load_body_motion(sd))


class BodyMotionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [BodyMotion_Loader]


async def comfy_entrypoint() -> BodyMotionExtension:
    return BodyMotionExtension()
