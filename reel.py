"""Turn one three-shot reference clip (body orbit, head orbit, expressions) into the three grids compose() takes.

Shot cuts are measured in the clip; frames are picked at fixed fractions of each shot.
"""
import numpy as np
from PIL import Image


BODY = (0.0, 0.24, 0.32, 0.40, 0.48, 0.64)      # front, 3/4, left profile, 3/4 back, back, right profile
HEADS = (0.05, 0.47, 0.58, 0.79, 0.68, 0.89)    # front, 3/4, left profile, back, 3/4, right profile
EXPR = (0.12, 0.36, 0.48, 0.60, 0.84, 0.96)

PROMPT = (
    "subject_definitions: <Subject 1> is the person in <Picture 1> and <Picture 2>, with the same face, hair, skin, "
    "build and clothing. summary: [reference generation] A studio character reference reel of <Subject 1>: a full body "
    "turnaround, a head turnaround and six facial expressions. retention_analysis: <Subject 1> (appears in [Shot 1], "
    "[Shot 2], [Shot 3]): fully_preserved - face, hair and clothing{override}. detailed_description: Live-action, "
    "cinematic, a realistic studio photograph with soft even light on {background}, long lens. [Shot 1] Live-action, "
    "cinematic, a full body shot from head to boots of <Subject 1> standing as still as a statue{state}. The camera "
    "arcs a full circle around <Subject 1> with large amplitude at fast speed, from the front past the left side, the "
    "back and the right side to the front. [Shot 2] At 00:03.200, the camera cuts to a head and shoulders close-up of "
    "<Subject 1> holding perfectly still{state}. The camera arcs a full circle around the head with large amplitude at "
    "fast speed, from the face past the left profile, the back of the head and the right profile to the face. [Shot 3] "
    "At 00:05.600, the camera cuts to a locked-off front head and shoulders close-up of <Subject 1> looking into the "
    "lens{state}. The face moves through six clear expressions, each held for a moment: calm and neutral, then focused "
    "with narrowed eyes, then suspicious with a raised eyebrow and a sideways glance, then angry with bared teeth, then "
    "a smirk with one corner of the mouth raised, then open-mouthed laughter. overall_soundscape: Quiet studio room "
    "tone. non_diegetic_music: N/A")


def prompt(injuries, gear, background):
    """The changes are written into every shot: declared only once they drop out of later shots."""
    changes = "; ".join(t.strip(" .;") for t in (injuries, gear) if t.strip(" .;"))
    override = f", and these changes replace what <Picture 1> and <Picture 2> show in every shot: {changes}" if changes else ""
    state = f", and through the whole shot: {changes}" if changes else ""
    return PROMPT.format(override=override, state=state, background=background)


def cuts(frames):
    """Frame numbers where shot 2 and shot 3 start: the biggest jump near where the prompt asks for each cut."""
    n = len(frames)
    small = np.stack([np.asarray(f.convert("L").resize((64, 112)), dtype=np.float32) for f in frames])
    diff = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    out = []
    for nominal in (0.41, 0.72):
        lo, hi = int(n * (nominal - 0.09)), int(n * (nominal + 0.09))
        out.append(lo + int(diff[lo:hi].argmax()) + 1)
    return out


def pick(frames, start, end, fractions):
    return [frames[min(end - 1, start + int(round((end - start) * f)))] for f in fractions]


def level(im, target):
    """Shift a frame so its backdrop matches the others; stops bands between the figures."""
    a = np.asarray(im, dtype=np.int16)
    edge = max(4, a.shape[1] // 50)
    back = np.median(np.concatenate([a[:, :edge], a[:, -edge:]], axis=1).reshape(-1, 3), axis=0)
    return Image.fromarray((a + (target - back).astype(np.int16)).clip(0, 255).astype(np.uint8))


def backdrop(im):
    a = np.asarray(im, dtype=np.int16)
    edge = max(4, a.shape[1] // 50)
    return np.median(np.concatenate([a[:, :edge], a[:, -edge:]], axis=1).reshape(-1, 3), axis=0)


def extent(im):
    """Bounding box of the figure by its edges. The backdrop is smooth, so shading and vignetting do not count."""
    a = np.asarray(im.convert("L"), dtype=np.int16)
    sharp = (np.abs(np.diff(a, axis=1))[:-1] > 14) | (np.abs(np.diff(a, axis=0))[:, :-1] > 14)
    cols = np.where(sharp.sum(axis=0) > 4)[0]
    rows = np.where(sharp.sum(axis=1) > 3)[0]
    if len(cols) < 2 or len(rows) < 2:
        return (0, 0, im.width, im.height)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def grid(tiles, cols):
    w, h = tiles[0].size
    g = Image.new("RGB", (w * cols, h * (len(tiles) // cols)))
    for i, t in enumerate(tiles):
        g.paste(t, ((i % cols) * w, (i // cols) * h))
    return g


def grids(frames):
    """frames: list of PIL images. Returns (body 6x1, heads 3x2, expressions 3x2)."""
    second, third = cuts(frames)
    body = pick(frames, 0, second, BODY)
    target = backdrop(body[0])
    body = [level(f, target) for f in body]
    boxes = [extent(f) for f in body]
    W, H = body[0].size
    # one crop width for all six, centred on each figure, so the scale matches between views
    w = min(W, int(max(b[2] - b[0] for b in boxes) * 1.06))
    # and one height: from the highest head to the lowest boot, with a little room
    pad = int(H * 0.03)
    top, bottom = max(0, min(b[1] for b in boxes) - pad), min(H, max(b[3] for b in boxes) + pad)
    tiles = []
    for f, b in zip(body, boxes):
        x = min(max((b[0] + b[2]) // 2 - w // 2, 0), W - w)
        tiles.append(f.crop((x, top, x + w, bottom)))
    heads = [f.crop((0, int(H * 0.05), W, int(H * 0.92))) for f in pick(frames, second, third, HEADS)]
    expr = [f.crop((0, int(H * 0.12), W, int(H * 0.85))) for f in pick(frames, third, len(frames), EXPR)]
    return grid(tiles, 6), grid(heads, 3), grid(expr, 3)
