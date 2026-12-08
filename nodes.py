import numpy as np
import torch
from PIL import Image

from .layout import HEAD_PANEL, TURNAROUND, compose, read_sheet, split_changes


def _pil(t):
    return Image.fromarray((t[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8))


def _tensor(im):
    return torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0)[None]


class UE_CharSheetInput:
    """Tells a photo from a sheet we made. For a sheet, cuts out the turnaround and head panels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "text": ("STRING", {"default": "", "multiline": True})}}

    RETURN_TYPES = ("BOOLEAN", "IMAGE", "IMAGE", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("is_sheet", "turnaround", "heads", "sheet", "injuries", "gear")
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, image, text):
        page = read_sheet(_pil(image))
        injuries, gear = split_changes(text)
        if page is None:
            return (False, image, image, image, injuries, gear)
        return (True, _tensor(page.crop(TURNAROUND)), _tensor(page.crop(HEAD_PANEL)), _tensor(page), injuries, gear)


class UE_CharSheetLayout:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"body": ("IMAGE",), "heads": ("IMAGE",), "expressions": ("IMAGE",),
                             "info": ("STRING", {"default": "", "multiline": True}),
                             "expression_names": ("STRING", {"default": ""})},
                "optional": {"previous": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, body, heads, expressions, info, expression_names, previous=None):
        page = compose(_pil(body), _pil(heads), _pil(expressions), info, expression_names,
                       None if previous is None else _pil(previous))
        return (_tensor(page),)


NODE_CLASS_MAPPINGS = {"UE_CharSheetLayout": UE_CharSheetLayout, "UE_CharSheetInput": UE_CharSheetInput}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_CharSheetLayout": "Character Sheet Layout (UE)",
                              "UE_CharSheetInput": "Character Sheet Input (UE)"}
