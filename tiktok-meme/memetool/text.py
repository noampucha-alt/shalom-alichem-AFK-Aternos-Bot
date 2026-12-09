"""Hebrew (RTL) + English text rendering with Google Fonts variable fonts.

Uses Pillow + libraqm (fribidi/harfbuzz) for correct bidi & shaping. Every Hebrew line is
wrapped in U+200F (RLM) so leading/trailing punctuation and numbers stay on the correct side.
"""
from functools import lru_cache
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from .config import FONTS, FONT_FILES

RLM = "‏"
HAS_RAQM = features.check("raqm")
HEB = re.compile(r"[֐-׿]")

FAMILY_ALIASES = {
    "heebo": "heebo", "rubik": "rubik", "frank": "frank", "frankruhl": "frank", "frank-ruhl": "frank",
    "playfair": "playfair", "cormorant": "cormorant",
}
WEIGHTS = {"thin": 100, "light": 300, "regular": 400, "medium": 500, "semibold": 600,
           "bold": 700, "extrabold": 800, "black": 900}


@lru_cache(maxsize=256)
def font(family="heebo", size=64, weight=700, italic=False):
    fam = FAMILY_ALIASES.get(family, family)
    key = f"{fam}-italic" if italic and f"{fam}-italic" in FONT_FILES else fam
    path = FONTS / FONT_FILES[key][1]
    if not path.exists():
        raise SystemExit(f"Font {path.name} missing - run: python meme.py setup")
    f = ImageFont.truetype(str(path), int(max(6, round(size))),
                           layout_engine=ImageFont.Layout.RAQM if HAS_RAQM else ImageFont.Layout.BASIC)
    try:
        axes = f.get_variation_axes()
        vals = []
        for a in axes:
            name = a.get("name", b"")
            name = name.decode() if isinstance(name, bytes) else str(name)
            if "eight" in name or name.lower().startswith("wght"):
                vals.append(int(np.clip(weight, a["minimum"], a["maximum"])))
            else:
                vals.append(a.get("default", a["minimum"]))
        f.set_variation_by_axes(vals)
    except Exception:  # static font
        pass
    return f


def is_rtl(s):
    return bool(HEB.search(s))


def _prep_line(line):
    if not is_rtl(line):
        return line, "ltr"
    if HAS_RAQM:
        return RLM + line + RLM, "rtl"
    from bidi.algorithm import get_display  # fallback without raqm
    return get_display(RLM + line + RLM, base_dir="R"), None


def text_width(s, f):
    s2, d = _prep_line(s)
    kw = {"direction": d, "language": "he"} if d == "rtl" and HAS_RAQM else {}
    return f.getlength(s2, **kw)


def wrap(text, f, max_width):
    """Greedy word wrap; explicit newlines / '|' are respected."""
    out = []
    for para in re.split(r"\n|\s*\|\s*", text.strip()):
        words = [w for w in re.split(r"[ \t]+", para) if w]  # no-break space (\u00a0) keeps words together
        if not words:
            continue
        cur = words[0]
        for w in words[1:]:
            if text_width(cur + " " + w, f) <= max_width:
                cur += " " + w
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


def balanced_wrap(text, f, max_width):
    """Wrap so lines are similar in length (nicer for memes than greedy)."""
    lines = wrap(text, f, max_width)
    if len(lines) < 2 or "|" in text or "\n" in text:
        return lines
    n = len(lines)
    lo, hi = max_width * 0.5, max_width
    best = lines
    for _ in range(12):  # binary search the narrowest width that keeps n lines
        mid = (lo + hi) / 2
        cand = wrap(text, f, mid)
        if len(cand) <= n:
            best, hi = cand, mid
        else:
            lo = mid
    return best


def render_block(text, family="heebo", size=72, weight=800, fill=(255, 255, 255), stroke=None,
                 stroke_width=0, max_width=None, align="center", line_spacing=1.12, shadow=None,
                 italic=False, balanced=True, pad=None):
    """Render (multi-line) text to an RGBA numpy array (RGB order, uint8).

    stroke: (r,g,b) outline color; shadow: dict(offset=(dx,dy), blur=px, alpha=0..1, color=(r,g,b)).
    Returns (rgba, meta) where meta has line boxes and the text-ink bbox inside the image.
    """
    f = font(family, size, weight, italic)
    if max_width:
        lines = balanced_wrap(text, f, max_width) if balanced else wrap(text, f, max_width)
    else:
        lines = [l for l in re.split(r"\n|\s*\|\s*", text.strip()) if l]
    asc, desc = f.getmetrics()
    lh = int(round(size * line_spacing))
    widths = [text_width(l, f) for l in lines]
    bw = int(np.ceil(max(widths))) if widths else 1
    sw = int(stroke_width) if stroke else 0
    pad = int(pad if pad is not None else max(4, sw * 2 + size * 0.15 + (shadow or {}).get("blur", 0) * 2
                                              + max(map(abs, (shadow or {}).get("offset", (0, 0))))))
    W = bw + 2 * pad
    H = lh * (len(lines) - 1) + asc + desc + 2 * pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, (l, w) in enumerate(zip(lines, widths)):
        if align == "center":
            x = pad + (bw - w) / 2
        elif align == "right":
            x = pad + bw - w
        else:
            x = pad
        y = pad + i * lh
        s2, direc = _prep_line(l)
        kw = {"direction": direc, "language": "he"} if direc == "rtl" and HAS_RAQM else {}
        d.text((x, y), s2, font=f, fill=tuple(fill) + (255,), stroke_width=sw,
               stroke_fill=tuple(stroke) + (255,) if stroke else None, **kw)
    arr = np.array(img)
    if shadow:
        a = arr[:, :, 3].astype(np.float32)
        dx, dy = shadow.get("offset", (0, 4))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        sa = cv2.warpAffine(a, M, (W, H))
        b = shadow.get("blur", 6)
        if b > 0:
            sa = cv2.GaussianBlur(sa, (0, 0), b)
        sa *= shadow.get("alpha", 0.5)
        col = np.array(shadow.get("color", (0, 0, 0)), np.float32)
        # composite text over shadow
        ta = a / 255
        sh = sa / 255
        out_a = ta + sh * (1 - ta)
        rgb = (arr[:, :, :3] * ta[..., None] + col * (sh * (1 - ta))[..., None]) / np.maximum(out_a, 1e-6)[..., None]
        arr = np.dstack([rgb, out_a * 255]).clip(0, 255).astype(np.uint8)
    ys, xs = np.nonzero(arr[:, :, 3] > 8)
    ink = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, W, H)
    return arr, {"lines": lines, "ink": ink, "pad": pad, "line_h": lh, "size": size}


def composite_rgba(frame_bgr, rgba, x, y, opacity=1.0):
    """Alpha-blend an RGBA (RGB order) sprite onto a BGR frame at top-left (x, y). In place."""
    H, W = frame_bgr.shape[:2]
    h, w = rgba.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return frame_bgr
    spr = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = (spr[:, :, 3:4].astype(np.float32) / 255) * opacity
    roi = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    rgb = spr[:, :, 2::-1].astype(np.float32)  # RGB -> BGR
    frame_bgr[y0:y1, x0:x1] = (rgb * a + roi * (1 - a) + 0.5).astype(np.uint8)
    return frame_bgr


def scale_rgba(rgba, s):
    if abs(s - 1) < 1e-3:
        return rgba
    h, w = rgba.shape[:2]
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    # premultiply to avoid dark fringes when resampling
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    pm = np.dstack([rgba[:, :, :3] * a, rgba[:, :, 3:4].astype(np.float32)])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    r = cv2.resize(pm, (nw, nh), interpolation=interp)
    a2 = np.clip(r[:, :, 3:4] / 255, 0, 1)
    rgb = r[:, :, :3] / np.maximum(a2, 1e-6)
    return np.dstack([rgb, a2 * 255]).clip(0, 255).astype(np.uint8)
