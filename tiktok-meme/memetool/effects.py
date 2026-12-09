"""TikTok-style effects on the 1080x1920 canvas. Every effect is a pure function of the frame
index + an event list, so any single frame can be rendered for previews exactly as in the
final render (no hidden state)."""
import math

import cv2
import numpy as np

from .config import OUT_W, OUT_H, OUT_FPS
from . import text as T

STYLES = {
    #            grade    grain  vign  push  punch  shake  flash  rgb    hits_every
    "dramatic": dict(grade="bw", grain=0.045, vignette=0.38, push=0.08, punch=0.12, shake=16, flash=0.85, rgb=0, auto_hits=2.6),
    "hype":     dict(grade="pop", grain=0.02, vignette=0.2, push=0.06, punch=0.12, shake=22, flash=0.75, rgb=6, auto_hits=1.3),
    "film":     dict(grade="film", grain=0.07, vignette=0.32, push=0.07, punch=0.0, shake=0, flash=0.6, rgb=0, auto_hits=0),
    # TikTok edit: fast cuts, punch + small shake + zoom-blur on every cut, slow drift inside each shot, snap text
    "edit":     dict(grade="bw", grain=0.05, vignette=0.32, push=0.0, shot_push=0.07, punch=0.07, shake=7, flash=0.0,
                     rgb=0, auto_hits=1, whip=0.16, pop_anim="snap"),
    # the page's own look: one static caption, slow push, no flashes/shake - the joke carries it
    "page":     dict(grade="none", grain=0.015, vignette=0.12, push=0.05, punch=0.0, shake=0, flash=0.0, rgb=0, auto_hits=0),
    "clean":    dict(grade="none", grain=0.0, vignette=0.0, push=0.0, punch=0.0, shake=0, flash=0.0, rgb=0, auto_hits=0),
}


# ------------------------------------------------------------------ easing
def ease_out_cubic(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out_back(x, s=1.70158):
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def bounce_scale(x):
    """0 -> overshoot 1.18 -> undershoot 0.94 -> settle 1.0 (x in seconds-normalised 0..1)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return 1 - math.exp(-6.5 * x) * math.cos(11 * x) * (1 - x * 0.2)


# ------------------------------------------------------------------ conform to 9:16
def _cover(img, W, H, fx=0.5, fy=0.5):
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    nw, nh = int(math.ceil(w * s)), int(math.ceil(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x = int(np.clip(fx * nw - W / 2, 0, nw - W))
    y = int(np.clip(fy * nh - H / 2, 0, nh - H))
    return r[y:y + H, x:x + W]


def conform(frame, mode="auto", focus=None, W=OUT_W, H=OUT_H, bg_cache=None):
    """Fit any aspect ratio into 1080x1920. modes: crop | blur | black | white | auto.
    focus: (fx, fy) normalised point to keep in frame when cropping (e.g. the face)."""
    h, w = frame.shape[:2]
    ar, tar = w / h, W / H
    if mode == "auto":
        mode = "crop" if abs(ar - tar) / tar < 0.12 else "blur"
    if mode == "crop":
        fx, fy = focus if focus else (0.5, 0.5)
        return _cover(frame, W, H, fx, fy)
    s = min(W / w, H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    fg = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if mode == "blur":
        small = cv2.resize(frame, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
        bg = _cover(small, W // 4, H // 4)
        bg = cv2.GaussianBlur(bg, (0, 0), 6)
        bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_CUBIC)
        canvas = (bg.astype(np.float32) * 0.55).astype(np.uint8)
    else:
        canvas = np.full((H, W, 3), 255 if mode == "white" else 0, np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    canvas[y:y + nh, x:x + nw] = fg
    return canvas


def conform_point(px, py, w, h, mode="auto", focus=None, W=OUT_W, H=OUT_H):
    """Where a source pixel (px, py) lands on the 1080x1920 canvas after conform()."""
    ar, tar = w / h, W / H
    if mode == "auto":
        mode = "crop" if abs(ar - tar) / tar < 0.12 else "blur"
    if mode == "crop":
        fx, fy = focus if focus else (0.5, 0.5)
        s = max(W / w, H / h)
        nw, nh = math.ceil(w * s), math.ceil(h * s)
        x0 = np.clip(fx * nw - W / 2, 0, nw - W)
        y0 = np.clip(fy * nh - H / 2, 0, nh - H)
        return px * s - x0, py * s - y0
    s = min(W / w, H / h)
    return (W - w * s) / 2 + px * s, (H - h * s) / 2 + py * s


# ------------------------------------------------------------------ grading
def _curve_lut(points):
    xs, ys = zip(*points)
    return np.interp(np.arange(256), xs, ys).clip(0, 255).astype(np.uint8)


LUT_BW = _curve_lut([(0, 0), (28, 6), (70, 48), (128, 128), (190, 214), (235, 250), (255, 255)])
LUT_POP = _curve_lut([(0, 4), (64, 52), (128, 130), (192, 206), (255, 252)])
LUT_FILM = _curve_lut([(0, 18), (40, 42), (128, 126), (210, 206), (255, 238)])


def grade(img, look):
    if look == "none":
        return img
    if look == "bw":
        # luminance with a red-ish channel mix (classic orange-filter B&W: nicer skin)
        f = img.astype(np.float32)
        y = 0.20 * f[:, :, 0] + 0.45 * f[:, :, 1] + 0.35 * f[:, :, 2]
        y = cv2.LUT(y.clip(0, 255).astype(np.uint8), LUT_BW)
        return cv2.merge([y, y, y])
    if look == "pop":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = (hsv[:, :, 1] * 1.22).clip(0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return cv2.LUT(out, LUT_POP)
    if look == "film":
        f = img.astype(np.float32) / 255
        lum = (0.11 * f[:, :, 0] + 0.59 * f[:, :, 1] + 0.3 * f[:, :, 2])[..., None]
        f = lum + (f - lum) * 0.82                           # slightly desaturated
        sh = np.clip(1 - lum * 2, 0, 1)                      # teal shadows, warm highlights
        hi = np.clip(lum * 2 - 1, 0, 1)
        f = f + sh * np.float32([0.035, 0.018, -0.02]) + hi * np.float32([-0.03, 0.0, 0.035])
        out = (f.clip(0, 1) * 255).astype(np.uint8)
        return cv2.LUT(out, LUT_FILM)
    raise ValueError(look)


_VIG = {}


def vignette(img, strength):
    if strength <= 0:
        return img
    H, W = img.shape[:2]
    key = (H, W, strength)
    if key not in _VIG:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / math.sqrt(2)
        _VIG[key] = (1 - strength * np.clip((r - 0.35) / 0.65, 0, 1) ** 1.8)[..., None].astype(np.float32)
    return (img.astype(np.float32) * _VIG[key]).astype(np.uint8)


def grain(img, amount, seed):
    """Film grain: luminance noise, ~1.6px grain size, different every frame."""
    if amount <= 0:
        return img
    H, W = img.shape[:2]
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR)
    f = img.astype(np.float32)
    lum = f.mean(2, keepdims=True) / 255
    w = 4 * lum * (1 - lum) + 0.25          # grain strongest in mid-tones (like real film)
    return (f + n[..., None] * amount * 255 * w).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------ camera
def _noise1d(t, seed):
    """Smooth pseudo-random signal in [-1, 1]."""
    r = np.random.default_rng(seed).uniform(0, 2 * math.pi, 3)
    return (math.sin(t * 37.1 + r[0]) * 0.5 + math.sin(t * 61.7 + r[1]) * 0.3 + math.sin(t * 97.3 + r[2]) * 0.2)


def camera(fi, n, st, hits, focus=(0.5, 0.45), shot=None):
    """Zoom / offset / rotation for frame fi given hit times (seconds). shot=(frame in shot, shot length)."""
    t = fi / OUT_FPS
    dur = max(n / OUT_FPS, 1e-3)
    zoom = 1 + st["push"] * ease_in_out(t / dur)
    if st.get("shot_push") and shot:
        zoom += st["shot_push"] * (shot[0] / max(shot[1] - 1, 1))  # constant drift inside every shot
    dx = dy = rot = 0.0
    for k, h in enumerate(hits):
        dt = t - h
        if dt < 0 or dt > 1.2:
            continue
        if st["punch"]:
            attack = ease_out_cubic(dt / 0.10)
            zoom += st["punch"] * attack * math.exp(-max(0, dt - 0.10) / 0.28)
        if st["shake"]:
            env = math.exp(-dt / 0.16)
            dx += st["shake"] * env * _noise1d(dt, k * 3 + 1)
            dy += st["shake"] * env * _noise1d(dt, k * 3 + 2)
            rot += 0.9 * env * _noise1d(dt, k * 3 + 3) * st["shake"] / 16
    return zoom, dx, dy, rot, focus


def apply_camera(img, zoom, dx, dy, rot, focus):
    if abs(zoom - 1) < 1e-4 and abs(dx) < 0.05 and abs(dy) < 0.05 and abs(rot) < 1e-3:
        return img
    H, W = img.shape[:2]
    fx, fy = focus[0] * W, focus[1] * H
    # keep the zoom centre such that the frame stays covered
    z = max(zoom, 1.0)
    M = cv2.getRotationMatrix2D((fx, fy), rot, z)
    M[0, 2] += dx
    M[1, 2] += dy
    # rotation/shake could reveal borders: extra zoom margin
    margin = 1 + (abs(dx) + abs(dy)) / min(W, H) * 2.2 + abs(math.radians(rot)) * 1.1
    if margin > 1.0001:
        M2 = cv2.getRotationMatrix2D((W / 2, H / 2), 0, margin)
        M = (np.vstack([M2, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2]
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def zoom_blur(img, amount):
    """Radial zoom blur (whip transition). amount ~0.1-0.2 at the cut."""
    if amount <= 0.01:
        return img
    H, W = img.shape[:2]
    acc = img.astype(np.float32)
    k = 5
    for i in range(1, k):
        s = 1 + amount * i / k
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, s)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return (acc / k).astype(np.uint8)


def flash_alpha(fi, flashes, strength):
    if strength <= 0:
        return 0.0
    t = fi / OUT_FPS
    a = 0.0
    for f in flashes:
        dt = t - f
        if -1.0 / OUT_FPS < dt < 0.45:
            a = max(a, strength * (1 if dt < 0.5 / OUT_FPS else math.exp(-dt / 0.11)))
    return a


def rgb_split(img, px):
    if px < 0.5:
        return img
    b, g, r = cv2.split(img)
    M1 = np.float32([[1, 0, px], [0, 1, 0]])
    M2 = np.float32([[1, 0, -px], [0, 1, 0]])
    r = cv2.warpAffine(r, M1, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    b = cv2.warpAffine(b, M2, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return cv2.merge([b, g, r])


# ------------------------------------------------------------------ pop-up text
class PopText:
    """Hebrew text that bounces in (scale overshoot + tiny rotation settle) and pops out."""

    def __init__(self, text, t0, t1, pos="top", family="rubik", weight=900, size=92,
                 fill=(255, 255, 255), stroke=(0, 0, 0), stroke_w=7, highlight=None, anim="bounce"):
        self.t0, self.t1, self.pos, self.anim = t0, t1, pos, anim
        if anim == "snap":  # edit-style title: no outline, soft shadow, hard cut in
            stroke, stroke_w = None, 0
        rgba, _ = T.render_block(text, family, size, weight, fill=fill, stroke=stroke, stroke_width=stroke_w,
                                 max_width=OUT_W * 0.84,
                                 shadow=dict(offset=(0, 4), blur=14, alpha=0.85) if anim == "snap"
                                 else dict(offset=(0, 6), blur=8, alpha=0.55))
        if highlight:  # colored rounded box behind the text (TikTok caption style)
            h, w = rgba.shape[:2]
            box = np.zeros((h, w, 4), np.uint8)
            cv2.rectangle(box, (6, 6), (w - 7, h - 7), tuple(int(c) for c in highlight) + (235,), -1, cv2.LINE_AA)  # RGBA sprite
            a = rgba[:, :, 3:4] / 255
            rgba = np.dstack([(rgba[:, :, :3] * a + box[:, :, :3] * (1 - a)), np.maximum(rgba[:, :, 3], box[:, :, 3])]).astype(np.uint8)
        self.rgba = rgba

    def draw(self, img, fi):
        t = fi / OUT_FPS
        if t < self.t0 or t > self.t1:
            return img
        dt = t - self.t0
        if self.anim == "snap":  # 1.22x -> 1.0 in 4 frames, no rotation, hard cut out
            s = 1 + 0.22 * (1 - ease_out_cubic(dt / 0.13))
            spr = T.scale_rgba(self.rgba, s)
            H, W = img.shape[:2]
            cy = {"top": H * 0.2, "center": H * 0.5, "lower": H * 0.62, "bottom": H * 0.72}.get(self.pos, H * 0.2)
            return T.composite_rgba(img, spr, (W - spr.shape[1]) / 2, cy - spr.shape[0] / 2)
        s = bounce_scale(dt / 0.55)
        if self.t1 - t < 0.12:                       # quick pop-out
            s *= max(0.0, (self.t1 - t) / 0.12) ** 0.7
        if s < 0.02:
            return img
        rot = 6 * math.exp(-dt * 7) * math.cos(dt * 18)
        spr = T.scale_rgba(self.rgba, s)
        if abs(rot) > 0.2:
            h, w = spr.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1)
            spr = cv2.warpAffine(spr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        H, W = img.shape[:2]
        cy = {"top": H * 0.2, "center": H * 0.5, "lower": H * 0.62, "bottom": H * 0.72}.get(self.pos, H * 0.2)
        return T.composite_rgba(img, spr, (W - spr.shape[1]) / 2, cy - spr.shape[0] / 2)


class NativeCaption:
    """TikTok-native caption: static for the whole clip, centred, one rounded box per line (merged).

    style: box (black text on white), dark (white text on black), outline (white text, heavy black stroke)."""

    def __init__(self, text, style="box", y=0.30, t0=0.0, t1=1e9, size=56, family="heebo"):
        self.t0, self.t1, self.y = t0, t1, y
        if style == "outline":
            rgba, _ = T.render_block(text, "rubik", int(size * 1.25), 800, fill=(255, 255, 255), stroke=(0, 0, 0),
                                     stroke_width=max(4, int(size * 0.11)), max_width=OUT_W * 0.86,
                                     shadow=dict(offset=(0, 3), blur=4, alpha=0.4))
            self.rgba = rgba
            return
        fg, bg = ((0, 0, 0), (255, 255, 255)) if style == "box" else ((255, 255, 255), (0, 0, 0))
        f = T.font(family, size, 600)
        lines = T.balanced_wrap(text, f, OUT_W * 0.80)
        px, py, lh = int(size * 0.42), int(size * 0.20), int(size * 1.42)
        widths = [T.text_width(l, f) for l in lines]
        bw = int(max(widths)) + 2 * px
        Wd, Hd = bw + 8, lh * len(lines) + 8
        box = np.zeros((Hd, Wd), np.uint8)
        r = int(size * 0.32)
        for i, w in enumerate(widths):
            x0 = int((Wd - w) / 2 - px); x1 = int((Wd + w) / 2 + px)
            y0 = 4 + i * lh; y1 = y0 + lh
            cv2.rectangle(box, (x0 + r, y0), (x1 - r, y1), 255, -1)
            cv2.rectangle(box, (x0, y0 + r), (x1, y1 - r), 255, -1)
            for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(box, (cx, cy), r, 255, -1, cv2.LINE_AA)
        # fill the concave corners where a narrow line meets a wider one (TikTok merges the boxes)
        box = cv2.morphologyEx(box, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
        rgba = np.zeros((Hd, Wd, 4), np.uint8)
        rgba[:, :, :3] = bg
        rgba[:, :, 3] = (box.astype(np.float32) * 0.97).astype(np.uint8)
        for i, l in enumerate(lines):
            spr, meta = T.render_block(l, family, size, 600, fill=fg, max_width=None, pad=0)
            ink = meta["ink"]
            x = (Wd - spr.shape[1]) / 2
            y = 4 + i * lh + (lh - spr.shape[0]) / 2
            a = spr[:, :, 3:4].astype(np.float32) / 255
            ys, xs = int(round(y)), int(round(x))
            roi = rgba[ys:ys + spr.shape[0], xs:xs + spr.shape[1]]
            roi[:, :, :3] = (spr[:, :, :3] * a + roi[:, :, :3] * (1 - a)).astype(np.uint8)
            roi[:, :, 3] = np.maximum(roi[:, :, 3], spr[:, :, 3])
        self.rgba = rgba

    def box(self, H=OUT_H, W=OUT_W):
        h, w = self.rgba.shape[:2]
        x, y = (W - w) / 2, H * self.y - h / 2
        return (x, y, x + w, y + h)

    def draw(self, img, fi):
        t = fi / OUT_FPS
        if t < self.t0 or t > self.t1:
            return img
        x, y, _, _ = self.box(*img.shape[:2])
        return T.composite_rgba(img, self.rgba, x, y)


def finish(img, fi, st, seed=0):
    """Grade -> vignette -> grain (applied after camera so grain doesn't zoom)."""
    img = grade(img, st["grade"])
    img = vignette(img, st["vignette"])
    img = grain(img, st["grain"], seed * 100003 + fi)
    return img
