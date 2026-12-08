import numpy as np
import torch
from PIL import Image

from . import reel
from .layout import HEAD_PANEL, TURNAROUND, compose, expression_grid, read_sheet, split_changes


def _pil(t):
    return Image.fromarray((t[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8))


def _tensor(im):
    return torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0)[None]


class UE_CharSheetInput:
    """Tells a photo from a sheet we made. For a sheet, cuts out the turnaround and head panels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "text": ("STRING", {"default": "", "multiline": True})}}

    RETURN_TYPES = ("BOOLEAN", "IMAGE", "IMAGE", "IMAGE", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("is_sheet", "turnaround", "heads", "sheet", "injuries", "gear", "expressions")
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, image, text):
        page = read_sheet(_pil(image))
        injuries, gear = split_changes(text)
        if page is None:
            return (False, image, image, image, injuries, gear, image)
        return (True, _tensor(page.crop(TURNAROUND)), _tensor(page.crop(HEAD_PANEL)), _tensor(page), injuries, gear, _tensor(expression_grid(page)))


class UE_CharSheetLayout:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"body": ("IMAGE",), "heads": ("IMAGE",), "expressions": ("IMAGE",),
                             "info": ("STRING", {"default": "", "multiline": True}),
                             "expression_names": ("STRING", {"default": ""})},
                "optional": {"previous": ("IMAGE",), "portrait": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, body, heads, expressions, info, expression_names, previous=None, portrait=None):
        page = compose(_pil(body), _pil(heads), _pil(expressions), info, expression_names,
                       None if previous is None else _pil(previous),
                       None if portrait is None else _pil(portrait))
        return (_tensor(page),)


class UE_CharSheetReelPrompt:
    """Writes the three-shot video prompt, with the changes restated in every shot."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {k: ("STRING", {"default": "", "multiline": True}) for k in ("injuries", "gear", "background")},
                "optional": {"edit1": ("IMAGE",), "edit2": ("IMAGE",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, injuries, gear, background, edit1=None, edit2=None):
        edits = (edit1 is not None) + (edit2 is not None)
        return (reel.prompt(injuries, gear, background, edits),)


class UE_CharSheetReel:
    """Picks the sheet panels out of the video frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"frames": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("body", "heads", "portrait")
    FUNCTION = "run"
    CATEGORY = "UnlimitedEditing/character"

    def run(self, frames):
        images = [_pil(frames[i:i + 1]) for i in range(len(frames))]
        return tuple(_tensor(g) for g in reel.grids(images))


NODE_CLASS_MAPPINGS = {"UE_CharSheetLayout": UE_CharSheetLayout, "UE_CharSheetInput": UE_CharSheetInput,
                       "UE_CharSheetReelPrompt": UE_CharSheetReelPrompt, "UE_CharSheetReel": UE_CharSheetReel}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_CharSheetLayout": "Character Sheet Layout (UE)",
                              "UE_CharSheetInput": "Character Sheet Input (UE)"}
