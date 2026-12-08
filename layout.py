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


def cells(im, cols, rows, inset=0.008):
    cw, ch = im.width / cols, im.height / rows
    dx, dy = int(cw * inset), int(ch * inset)
    return [im.crop((int(c * cw) + dx, int(r * ch) + dy, int((c + 1) * cw) - dx, int((r + 1) * ch) - dy))
            for r in range(rows) for c in range(cols)]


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
    views = cells(body, 6, 1, inset=0.0)

    def part(src, fx, fy, fh):
        x0, y0, x1, y1 = bbox(src)
        h = (y1 - y0) * fh
        return around(src, x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy, h * aspect, h, aspect)

    front, side, back = views[0], views[2], views[4]
    return [
        part(heads[0], 0.42, 0.49, 0.13),   # eye
        part(heads[0], 0.37, 0.60, 0.13),   # skin
        part(heads[2], 0.55, 0.48, 0.34),   # ear and side of head
        part(heads[3], 0.50, 0.35, 0.40),   # hair
        part(front, 0.50, 0.24, 0.15),      # chest
        part(front, 0.50, 0.47, 0.15),      # waist
        part(side, 0.50, 0.55, 0.22),       # side of clothing
        part(back, 0.50, 0.28, 0.22),       # upper back
        part(front, 0.30, 0.94, 0.12),      # footwear
    ]


def swatches(body, head_front):
    def median(src, fx, fy, r=0.025):
        x0, y0, x1, y1 = bbox(src)
        cx, cy = x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy
        d = max(3, int((x1 - x0) * r))
        a = np.asarray(src.convert("RGB").crop((int(cx) - d, int(cy) - d, int(cx) + d, int(cy) + d)))
        return tuple(int(v) for v in np.median(a.reshape(-1, 3), axis=0))

    front = cells(body, 6, 1, inset=0.0)[0]
    return [("Skin", median(head_front, 0.40, 0.52)), ("Hair", median(head_front, 0.50, 0.07)),
            ("Top", median(front, 0.50, 0.28)), ("Bottom", median(front, 0.42, 0.60)),
            ("Shoes", median(front, 0.35, 0.965))]


def compose(body, heads_grid, expr_grid, info="", expression_names=""):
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
    page.paste(cover(heads[1], 580, 850), (30, 198))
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
    page.paste(cover(body, 2310, 1620, fy=0.5), (636, 20))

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
    return page
