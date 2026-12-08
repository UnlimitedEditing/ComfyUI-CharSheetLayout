"""Turn one reference clip into the three grids and the portrait compose() takes.

The clip is a list of short held shots: one per body angle, one per head angle, then one expression shot. Each angle
has its own shot because an orbiting camera turns at a different speed every run. Cuts are measured in the clip.
"""
import numpy as np
from PIL import Image

FPS = 24
FRAMES = 328                                    # 17k+5 grid, 13.7 s
BODY_S, HEAD_S = 0.75, 0.7                      # seconds per held shot
EXPR = (0.09, 0.26, 0.42, 0.59, 0.76, 0.92)     # middle of six equal holds inside the last shot

# front, 3/4, side facing left, 3/4 back, back, side facing right: the order the sheet shows them
BODY_VIEWS = (
    "seen straight from the front, facing the camera",
    "in three-quarter front view, turned halfway so the face points toward the left edge of the frame",
    "in strict side profile at 90 degrees, the nose pointing to the left edge of the frame",
    "in three-quarter view from behind, mostly the back visible, turned toward the left edge of the frame",
    "seen straight from behind, the back to the camera and the face hidden",
    "in strict side profile at 90 degrees, the nose pointing to the right edge of the frame",
)
HEAD_VIEWS = (
    BODY_VIEWS[0],
    BODY_VIEWS[1],
    BODY_VIEWS[2],
    "seen straight from behind, only the back of the head and the back of the neck, the face hidden",
    "in three-quarter front view, turned halfway so the face points toward the right edge of the frame",
    BODY_VIEWS[5],
)
SHOTS = len(BODY_VIEWS) + len(HEAD_VIEWS) + 1
# start of every shot after the first, in seconds
STARTS = [BODY_S * i for i in range(1, 7)] + [BODY_S * 6 + HEAD_S * i for i in range(1, 7)]

EXPRESSIONS = (
    "The face moves through six strongly different expressions, snapping from one to the next and holding each for "
    "most of a second: first calm and relaxed with a closed mouth; second intense concentration, chin lowered, brows "
    "knitted, lips pressed tight, a hard direct stare; third deep suspicion, head tilted, one eyebrow raised very high, "
    "looking hard to the side, mouth pulled flat; fourth furious, brows slammed down, nose wrinkled, mouth open in a "
    "snarl with bared teeth; fifth a sly smirk, one corner of the closed mouth raised high; sixth laughing loudly with "
    "the mouth wide open.")


def stamp(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"


def prompt(injuries, gear, background):
    """The changes are written into every shot: declared only once they drop out of later shots."""
    changes = "; ".join(t.strip(" .;") for t in (injuries, gear) if t.strip(" .;"))
    override = f", and these changes replace what <Picture 1> and <Picture 2> show in every shot: {changes}" if changes else ""
    state = f", and through the whole shot: {changes}" if changes else ""
    shots = [f"a locked-off full body shot from head to boots of <Subject 1> standing as still as a statue, {v}{state}."
             for v in BODY_VIEWS]
    shots += [f"a locked-off head and shoulders close-up of <Subject 1> holding perfectly still, {v}{state}."
              for v in HEAD_VIEWS]
    shots.append("a locked-off front head and shoulders close-up of <Subject 1> looking into the lens"
                 f"{state}. {EXPRESSIONS}")
    text = ["[Shot 1] Live-action, cinematic, " + shots[0]]
    text += [f"[Shot {n}] At {stamp(t)}, the camera cuts to {s}" for n, t, s in zip(range(2, SHOTS + 1), STARTS, shots[1:])]
    appears = ", ".join(f"[Shot {n}]" for n in range(1, SHOTS + 1))
    return (
        "subject_definitions: <Subject 1> is the person in <Picture 1> and <Picture 2>, with the same face, hair, skin, "
        "build and clothing. summary: [reference generation] A studio character reference reel of <Subject 1>: held "
        "full body views, held head views and six facial expressions. retention_analysis: <Subject 1> (appears in "
        f"{appears}): fully_preserved - face, hair and clothing{override}. detailed_description: Live-action, "
        f"cinematic, a realistic studio photograph with soft even light on {background}, long lens. " + " ".join(text) +
        " overall_soundscape: Quiet studio room tone. non_diegetic_music: N/A")


def segments(frames):
    """(start, end) of each shot: the biggest jump close to where the prompt asks for each cut, which lands late."""
    n = len(frames)
    small = np.stack([np.asarray(f.convert("L").resize((64, 112)), dtype=np.float32) for f in frames])
    diff = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    edges = [0]
    for t in STARTS:
        at = int(round(t * FPS))
        lo, hi = max(edges[-1] + 6, at - 4), min(len(diff), at + 11)
        edges.append(lo + int(diff[lo:hi].argmax()) + 1 if hi > lo else min(n - 1, at))
    edges.append(n)
    return list(zip(edges[:-1], edges[1:]))


def at(frames, start, end, fraction):
    return frames[min(end - 1, start + int(round((end - start) * fraction)))]


def level(im, target):
    """Shift a frame so its backdrop matches the others; stops bands between the figures."""
    a = np.asarray(im, dtype=np.int16)
    return Image.fromarray((a + (target - backdrop(im)).astype(np.int16)).clip(0, 255).astype(np.uint8))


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


def figures(shots):
    """Crop the six body frames to one size and scale, centred on each figure."""
    W, H = shots[0].size
    boxes = []
    for i, f in enumerate(shots):
        x0, y0, x1, y1 = extent(f)
        h = y1 - y0
        # shots are framed independently, so scale each figure to the same height
        boxes.append((x0, y0, x1, y1, h))
    tall = int(np.median([b[4] for b in boxes]))
    pad = int(tall * 0.03)
    scaled = []
    for f, (x0, y0, x1, y1, h) in zip(shots, boxes):
        s = tall / h
        big = f.resize((round(W * s), round(H * s)), Image.LANCZOS)
        scaled.append((big, (x0 + x1) / 2 * s, y0 * s, (x1 - x0) * s))
    w = min(min(b.width for b, *_ in scaled), int(max(s[3] for s in scaled) * 1.06))
    height = tall + 2 * pad
    tiles = []
    for big, cx, top, _ in scaled:
        x = int(min(max(cx - w / 2, 0), big.width - w))
        y = int(min(max(top - pad, 0), max(0, big.height - height)))
        tiles.append(big.crop((x, y, x + w, y + height)))
    return grid(tiles, 6)


def grids(frames):
    """frames: list of PIL images. Returns (body 6x1, heads 3x2, expressions 3x2, portrait)."""
    shots = segments(frames)
    held = [at(frames, a, b, 0.6) for a, b in shots[:12]]
    target = backdrop(held[0])
    body = figures([level(f, target) for f in held[:6]])
    H, W = held[0].size[1], held[0].size[0]
    head = lambda f: f.crop((0, int(H * 0.05), W, int(H * 0.92)))
    heads = grid([head(f) for f in held[6:]], 3)
    expr = grid([at(frames, *shots[12], f).crop((0, int(H * 0.12), W, int(H * 0.85))) for f in EXPR], 3)
    return body, heads, expr, head(held[7])     # the portrait is the three-quarter head view
