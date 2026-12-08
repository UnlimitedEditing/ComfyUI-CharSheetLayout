"""Turn one reference clip into the body and head grids and the portrait compose() takes.

The clip is two shots, a body orbit and a head orbit. Each asks for one full turn at a steady pace that then stops,
so a viewing angle is a fraction of the turning time. The cut, the moment the camera starts moving and the moment it
stops are measured in the clip: the model waits a little first and takes a little longer than asked.
"""
import numpy as np
from PIL import Image

FPS = 24
TURN_S = 4.0                                    # one full turn
SHOT_S = 5.0                                    # the turn plus waiting and stopping
TURN_FRAMES = 102                               # what the model really takes; 260 frames (17k+5 grid) in the clip
# degrees for each sheet slot; the model picks the direction of travel, which only mirrors the order of the views
BODY_AT = (0, 45, 90, 135, 180, 270)            # front, 3/4, side facing left, 3/4 back, back, side facing right
HEAD_AT = (0, 45, 90, 180, 315, 270)            # front, 3/4, side, back, other 3/4, other side

TURN = ("The camera rotates around <Subject 1> at a perfectly steady constant pace with no easing in or out, completing "
        f"exactly one full 360 degree rotation in exactly {TURN_S:g} seconds, from the front past the left side, the back "
        "and the right side to the front, and then comes to a complete stop.")


def stamp(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"


def prompt(injuries, gear, background, edits=0):
    """The changes are written into every shot: declared only once they drop out of later shots.

    edits = number of edited pictures. The first is <Picture 1> and says who the character is now; the old sheet
    follows as <Picture 2>; a second edit is <Picture 3>. Listing the old sheet first made the model ignore the edit.
    """
    changes = "; ".join(t.strip(" .;") for t in (injuries, gear) if t.strip(" .;"))
    override = f", and these changes replace what <Picture 1> and <Picture 2> show in every shot: {changes}" if changes else ""
    state = f", and through the whole shot: {changes}" if changes else ""
    people, kept = "<Picture 1> and <Picture 2>", "face, hair and clothing"
    if edits:
        new = "<Picture 1> and <Picture 3>" if edits > 1 else "<Picture 1>"
        people = new
        kept = f"face, hair, body, clothing, gear and injuries exactly as in {new}"
        override = (f". <Picture 2> is an older picture of <Subject 1> from before these changes: take from it only the "
                    f"shape of sides that {new} cannot show, never anything that {new} contradicts"
                    + (f". The changes: {changes}" if changes else ""))
        state = f", one single person looking exactly as in {new}" + (f", with {changes}" if changes else "")
    return (
        f"subject_definitions: <Subject 1> is the person in {people}, with the same face, hair, skin, "
        "build and clothing. summary: [reference generation] A studio character reference reel of <Subject 1>: a full "
        "body turnaround and a head turnaround. retention_analysis: <Subject 1> (appears in [Shot 1], [Shot 2]): "
        f"fully_preserved - {kept}{override}. detailed_description: Live-action, cinematic, a realistic "
        f"studio photograph with soft even light on {background}, long lens. [Shot 1] Live-action, cinematic, a full "
        "body shot of <Subject 1> standing as still as a statue, the whole figure from the top of the head to the soles "
        f"of the boots in frame{state}. {TURN} [Shot 2] At {stamp(SHOT_S)}, the camera cuts to a head and shoulders "
        f"close-up of <Subject 1> holding perfectly still, starting from the front{state}. {TURN} "
        "overall_soundscape: Quiet studio room tone. non_diegetic_music: N/A")


def turns(frames):
    """For each of the two shots: (frame the turn starts, number of frames one full turn takes)."""
    n = len(frames)
    small = np.stack([np.asarray(f.convert("L").resize((64, 112)), dtype=np.float32) for f in frames])
    diff = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    lo, hi = int(n * 0.3), int(n * 0.7)
    cut = lo + int(diff[lo:hi].argmax()) + 1
    out = []
    body = TURN_FRAMES
    for start, end in ((0, cut), (cut, n)):
        motion = np.convolve(diff[start:end - 1], np.ones(5) / 5, mode="same")
        moving = motion > np.percentile(motion, 75) * 0.35
        first = next((i for i in range(len(moving) - 6) if moving[i:i + 6].all()), 0)
        stop = next((i for i in range(first + 24, len(moving) - 6) if not moving[i:i + 6].any()), None)
        turn = None if stop is None else stop - first
        # no clear stop (the clip ran out) or an odd one: use the pace of the body turn
        if turn is None or abs(turn - body) > body * 0.2:
            turn = body
        body = turn
        out.append((start + first, turn))
        print(f"[CharSheetReel] shot {start}-{end}: turn starts at {start + first}, takes {turn} frames ({turn / FPS:.2f} s)")
    return out


def at(frames, start, turn, degrees):
    return frames[min(len(frames) - 1, start + int(round(turn * degrees / 360)))]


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
    boxes = [extent(f) for f in shots]
    tall = int(np.median([y1 - y0 for _, y0, _, y1 in boxes]))
    pad = int(tall * 0.03)
    scaled = []
    for f, (x0, y0, x1, y1) in zip(shots, boxes):
        # shots are framed independently, so even out the figure heights; a figure cut off by the frame keeps its size
        s = min(1.15, max(0.87, tall / (y1 - y0)))
        big = f.resize((round(W * s), round(H * s)), Image.LANCZOS)
        scaled.append((big, (x0 + x1) / 2 * s, y0 * s, (x1 - x0) * s))
    w = int(max(s[3] for s in scaled) * 1.06)
    height = tall + 2 * pad
    tiles = []
    for big, cx, top, _ in scaled:
        # anything outside the frame is backdrop colour, never black
        tile = Image.new("RGB", (w, height), tuple(int(v) for v in backdrop(big).clip(0, 255)))
        tile.paste(big, (int(w / 2 - cx), int(pad - top)))
        tiles.append(tile)
    return grid(tiles, 6)


def grids(frames):
    """frames: list of PIL images. Returns (body 6x1, heads 3x2, portrait)."""
    body_turn, head_turn = turns(frames)
    views = [at(frames, *body_turn, d) for d in BODY_AT]
    target = backdrop(views[0])
    body = figures([level(f, target) for f in views])
    W, H = views[0].size
    head = lambda f: f.crop((0, int(H * 0.05), W, int(H * 0.92)))
    tiles = [head(at(frames, *head_turn, d)) for d in HEAD_AT]
    return body, grid(tiles, 3), tiles[1]     # the portrait is the three-quarter view
