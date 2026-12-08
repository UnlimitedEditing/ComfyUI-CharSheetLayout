"""Lay three renders (body turnaround, 3x2 head grid, 3x2 expression grid) out as one 3840x2160 character sheet.

Pillow and numpy only. Text, headings, palette and detail tiles are made here, not by the image model.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
BG, LINE, TEXT, DIM = (92, 94, 99), (190, 192, 196), (245, 245, 245), (214, 215, 218)


def font(size):
    return ImageFont.load_default(size=size)


def write(d, xy, s, size, fill=TEXT, bold=0, anchor="la", max_w=None):
    while max_w and size > 14 and d.textlength(s, font=font(size)) > max_w:
        size -= 2
    d.text(xy, s, font=font(size), fill=fill, anchor=anchor, stroke_width=bold, stroke_fill=fill)


def heading(d, x, y, s, x2):
    write(d, (x, y), s, 38, bold=1)
    end = x + d.textlength(s, font=font(38)) + 24
    if end < x2:
        d.line([(end, y + 22), (x2, y + 22)], fill=LINE, width=3)


def foreground(im):
    """Boolean mask of pixels that differ from the backdrop, estimated per row from the left and right edges."""
    a = np.asarray(im.convert("RGB"), dtype=np.int16)
    edge = max(4, a.shape[1] // 100)
    back = np.median(np.concatenate([a[:, :edge], a[:, -edge:]], axis=1), axis=1, keepdims=True)
    return np.abs(a - back).sum(axis=2) > 42


def bbox(im):
    """Bounding box of the subject; ignores rows and columns with only specks. Whole image if nothing found."""
    m = foreground(im)
    cols = np.where(m.sum(axis=0) > m.shape[0] * 0.02)[0]
    rows = np.where(m.sum(axis=1) > m.shape[1] * 0.02)[0]
    if len(cols) < 2 or len(rows) < 2:
        return (0, 0, im.width, im.height)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def seams(im, n, axis):
    """Cut positions for n parts. The model's grid lines drift a little, so snap to the strongest edge nearby."""
    a = np.asarray(im.convert("L"), dtype=np.int16)
    size = a.shape[axis]
    step = np.abs(np.diff(a, axis=axis)).mean(axis=1 - axis)
    cuts = [0]
    for k in range(1, n):
        mid, r = size * k // n, int(size * 0.03)
        window = step[mid - r:mid + r]
        best = int(window.argmax())
        cuts.append(mid - r + best + 1 if window[best] > 3 * np.median(step) else mid)
    return cuts + [size]


def cells(im, cols, rows, inset=0.008, snap=True):
    xs = seams(im, cols, 1) if snap else [im.width * c // cols for c in range(cols + 1)]
    ys = seams(im, rows, 0) if snap else [im.height * r // rows for r in range(rows + 1)]
    out = []
    for r in range(rows):
        for c in range(cols):
            dx, dy = int((xs[c + 1] - xs[c]) * inset), int((ys[r + 1] - ys[r]) * inset)
            out.append(im.crop((xs[c] + dx, ys[r] + dy, xs[c + 1] - dx, ys[r + 1] - dy)))
    return out


def figures(body, n=6):
    """Split the turnaround between figures: cut at the emptiest column near each even division."""
    count = foreground(body).sum(axis=0)
    step = body.width / n
    cuts = [0]
    for k in range(1, n):
        lo, hi = int((k - 0.4) * step), int((k + 0.4) * step)
        window = count[lo:hi]
        empty = np.where(window <= window.min() + body.height * 0.005)[0]
        cuts.append(lo + int(empty[np.abs(empty + lo - k * step).argmin()]))
    cuts.append(body.width)
    return [body.crop((cuts[i], 0, cuts[i + 1], body.height)) for i in range(n)]


def contain(im, w, h):
    """Scale to fit inside w x h without losing anything; pad with the colour of the nearest edge."""
    s = min(w / im.width, h / im.height)
    small = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    a = np.array(small.convert("RGB"))
    x, y = (w - small.width) // 2, (h - small.height) // 2
    pad = ((y, h - small.height - y), (x, w - small.width - x), (0, 0))
    if pad[0] != (0, 0):
        # flat colour above and below: repeating the edge row smears floor shadows into stripes
        a[0], a[-1] = np.median(a[0], axis=0), np.median(a[-1], axis=0)
    return Image.fromarray(np.pad(a, pad, mode="edge"))


def cover(im, w, h, fx=0.5, fy=0.35):
    """Scale to fill w x h, cropping around the focus point."""
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    x = int((im.width - w) * fx)
    y = int((im.height - h) * fy)
    return im.crop((x, y, x + w, y + h))


def around(im, cx, cy, w, h, aspect):
    """Crop centred on (cx, cy), at least w x h, widened to the wanted aspect, kept inside the image."""
    w = max(w, h * aspect)
    h = w / aspect
    s = min(1.0, im.width / w, im.height / h)
    w, h = w * s, h * s
    x = min(max(cx - w / 2, 0), im.width - w)
    y = min(max(cy - h / 2, 0), im.height - h)
    return im.crop((int(x), int(y), int(x + w), int(y + h)))


def details(body, heads, aspect):
    """Nine close-up tiles cut from the high resolution renders. Positions are fractions of each subject's box."""
    views = figures(body)

    def part(src, fx, fy, fh):
        x0, y0, x1, y1 = bbox(src)
        h = (y1 - y0) * fh
        return around(src, x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy, h * aspect, h, aspect)

    def face(src, fx, down, fh):
        """Anchored on the top of the hair: `down` and `fh` are fractions of the head cell height."""
        x0, y0, x1, _ = bbox(src)
        h = src.height * fh
        return around(src, x0 + (x1 - x0) * fx, y0 + src.height * down, h * aspect, h, aspect)

    def boot(src):
        """Centre on the first boot: the leftmost solid run of pixels just above the floor shadow."""
        _, y0, _, y1 = bbox(src)
        band = foreground(src)[int(y1 - (y1 - y0) * 0.09): int(y1 - (y1 - y0) * 0.04)]
        solid = np.where(band.mean(axis=0) > 0.6)[0] if len(band) else []
        cx = src.width * 0.35
        if len(solid):
            runs = np.split(solid, np.where(np.diff(solid) > 3)[0] + 1)
            run = next((r for r in runs if len(r) > src.width * 0.05), runs[0])
            cx = float(run.mean())
        h = (y1 - y0) * 0.13
        return around(src, cx, y1 - h * 0.48, h * aspect, h, aspect)

    front, side, back = views[0], views[2], views[4]
    return [
        face(heads[0], 0.40, 0.32, 0.13),   # eye
        face(heads[0], 0.38, 0.43, 0.15),   # skin
        face(heads[2], 0.45, 0.38, 0.30),   # side of head
        part(heads[3], 0.50, 0.35, 0.40),   # hair
        part(front, 0.50, 0.24, 0.15),      # chest
        part(front, 0.50, 0.47, 0.15),      # waist
        part(side, 0.50, 0.55, 0.22),       # side of clothing
        part(back, 0.50, 0.28, 0.22),       # upper back
        boot(front),                        # footwear
    ]


def swatches(body, head_front):
    def median(src, fx, fy, r=0.025):
        x0, y0, x1, y1 = bbox(src)
        cx, cy = x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy
        d = max(3, int((x1 - x0) * r))
        a = np.asarray(src.convert("RGB").crop((int(cx) - d, int(cy) - d, int(cx) + d, int(cy) + d)))
        return tuple(int(v) for v in np.median(a.reshape(-1, 3), axis=0))

    def lowest(src):
        """Median of the subject pixels in the footwear band, so the backdrop between the feet never counts."""
        _, y0, _, y1 = bbox(src)
        top, bottom = int(y1 - (y1 - y0) * 0.08), int(y1 - (y1 - y0) * 0.03)
        a = np.asarray(src.convert("RGB"))[top:bottom][foreground(src)[top:bottom]]
        return tuple(int(v) for v in np.median(a, axis=0)) if len(a) else median(src, 0.35, 0.95)

    front = figures(body)[0]
    return [("Skin", median(head_front, 0.40, 0.52)), ("Hair", median(head_front, 0.50, 0.07)),
            ("Top", median(front, 0.50, 0.28)), ("Bottom", median(front, 0.42, 0.60)),
            ("Shoes", lowest(front))]


# Where the sheet keeps things, shared by compose() and read_sheet().
TURNAROUND = (636, 20, 2946, 1640)
HEAD_PANEL = (2992, 80, 3820, 928)
KEPT = ((0, 0, 624, 190), (0, 1060, 624, 1520))   # title and name block, carried over on an update


def read_sheet(im):
    """If `im` is a sheet made by compose() (any size), return it at 3840x2160, otherwise None.

    Looks for the flat panel grey in the margins and the two divider lines, so a 16:9 photo does not pass.
    """
    if abs(im.width / im.height - W / H) > 0.03:
        return None
    page = im.convert("RGB").resize((W, H), Image.LANCZOS)
    a = np.asarray(page, dtype=np.int16)

    def is_back(x, y):
        return np.abs(np.median(a[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3), axis=0) - BG).max() <= 14

    margins = [(626, 600), (12, 1900), (2956, 400), (2956, 2000), (3832, 1000), (3832, 2100), (1500, 2150),
               (300, 2152), (1500, 1690), (2000, 8)]
    if sum(is_back(x, y) for x, y in margins) < len(margins) - 1:
        return None
    upright = a[300:1900, 2962:2971].mean(axis=(0, 2)).max()
    level = a[1718:1727, 100:2800].mean(axis=(1, 2)).max()
    return page if min(upright, level) > sum(BG) / 3 + 30 else None


def expression_grid(page):
    """The six expression pictures of a sheet, labels removed, as one 3x2 grid. `page` is a sheet from read_sheet()."""
    grid = Image.new("RGB", (816, 1000))
    for i in range(6):
        x, y = 2992 + (i % 3) * 278, 1018 + (i // 3) * 562
        grid.paste(page.crop((x, y, x + 272, y + 500)), ((i % 3) * 272, (i // 3) * 500))
    return grid


def split_changes(text):
    """'injuries ... GEAR: items ...' -> (injuries, gear)."""
    low = text.lower()
    i = low.find("gear:")
    if i < 0:
        return text.strip(), ""
    return text[:i].strip(" ;|\n"), text[i + 5:].strip(" ;|\n")


def compose(body, heads_grid, expr_grid, info="", expression_names="", previous=None, portrait=None):
    """info = 'Name; Age: ..; Height: ..' (semicolons or new lines). The first part without a colon is the name."""
    parts = [p.strip() for p in info.replace("\n", ";").split(";") if p.strip()]
    name = next((p for p in parts if ":" not in p), "Character")
    facts = [p for p in parts if ":" in p][:8]
    names = [n.strip() for n in expression_names.split(",") if n.strip()]
    names = (names + ["Neutral", "Focused", "Suspicious", "Angry", "Smirking", "Laughing"][len(names):])[:6]

    heads, expr = cells(heads_grid, 3, 2), cells(expr_grid, 3, 2)
    page = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(page)

    # left column: title, portrait, facts, palette
    write(d, (30, 18), name.upper(), 82, bold=2, max_w=580)
    write(d, (36, 122), "CHARACTER TURNAROUND", 38, fill=DIM, max_w=570)
    d.line([(36, 178), (610, 178)], fill=LINE, width=3)
    page.paste(cover(heads[1] if portrait is None else portrait, 580, 850), (30, 198))
    write(d, (36, 1070), name.upper(), 44, bold=1, max_w=570)
    write(d, (36, 1126), "Character Reference", 32, fill=DIM)
    for i, fact in enumerate(facts):
        key, val = fact.split(":", 1)
        y = 1184 + i * 41
        write(d, (36, y), key.strip() + ":", 30, bold=1, max_w=200)
        x = 36 + min(200, d.textlength(key.strip() + ":", font=font(30))) + 14
        write(d, (x, y), val.strip(), 30, fill=DIM, max_w=610 - x)
    heading(d, 36, 1522, "COLOR PALETTE", 610)
    for i, (label, rgb) in enumerate(swatches(body, heads[0])):
        x = 36 + i * 116
        d.rectangle([x, 1578, x + 100, 1658], fill=rgb, outline=LINE, width=2)
        write(d, (x + 50, 1668), label, 26, fill=DIM, anchor="ma")

    # centre: the turnaround
    page.paste(contain(body, 2310, 1620), TURNAROUND[:2])

    # right column: head turnaround and expressions
    d.line([(2966, 20), (2966, H - 20)], fill=LINE, width=3)
    heading(d, 2992, 22, "HEAD TURNAROUND", 3816)
    for i, h in enumerate(heads):
        page.paste(cover(h, 272, 420), (2992 + (i % 3) * 278, 80 + (i // 3) * 428))
    heading(d, 2992, 960, "EXPRESSIONS", 3816)
    for i, e in enumerate(expr):
        x, y = 2992 + (i % 3) * 278, 1018 + (i // 3) * 562
        page.paste(cover(e, 272, 500), (x, y))
        write(d, (x + 136, y + 510), names[i], 32, anchor="ma", max_w=270)

    # bottom strip: details
    d.line([(24, 1722), (2944, 1722)], fill=LINE, width=3)
    heading(d, 30, 1742, "DETAILS", 2944)
    tw, gap = 316, 8
    for i, t in enumerate(details(body, heads, tw / 340)):
        page.paste(cover(t, tw, 340, fy=0.5), (30 + i * (tw + gap), 1800))
    if previous is not None:
        for box in KEPT:
            page.paste(previous.crop(box), box[:2])
    return page
