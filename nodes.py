import numpy as np
import torch
from PIL import Image

from .layout import compose


def _pil(t):
    return Image.fromarray((t[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8))


class UE_CharSheetLayout:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"body": ("IMAGE",), "heads": ("IMAGE",), "expressions": ("IMAGE",),
                             "info": ("STRING", {"default": "", "multiline": True}),
                             "expression_names": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, body, heads, expressions, info, expression_names):
        page = compose(_pil(body), _pil(heads), _pil(expressions), info, expression_names)
        return (torch.from_numpy(np.asarray(page).astype(np.float32) / 255.0)[None],)


NODE_CLASS_MAPPINGS = {"UE_CharSheetLayout": UE_CharSheetLayout}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_CharSheetLayout": "Character Sheet Layout (UE)"}
