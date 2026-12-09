"""Burned-in caption detection, tracking over time, glyph masks and style estimation."""
import difflib
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

_OCR = None


def ocr_engine():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


LATIN = re.compile(r"[A-Za-z]")
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def is_english(text):
    letters = LETTER.findall(text)
    lat = LATIN.findall(text)
    return len(lat) >= 2 and len(lat) >= 0.6 * max(1, len(letters))


def detect(frame, min_score=0.5, english_only=True, max_side=1600):
    """Return list of {box:(x0,y0,x1,y1), text, score} for text lines in a BGR frame."""
    H, W = frame.shape[:2]
    s = min(1.0, max_side / max(H, W))
    img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    res, _ = ocr_engine()(img)
    out = []
    for poly, text, score in res or []:
        score = float(score)
        if score < min_score or (english_only and not is_english(text)):
            continue
        p = np.array(poly, np.float32) / s
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        if (y1 - y0) < 8:
            continue
        out.append({"box": (float(x0), float(y0), float(x1), float(y1)), "text": text, "score": score})
    return out


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def _union(boxes):
    b = np.array(boxes)
    return (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())


def group_lines(dets):
    """Group detected lines into caption blocks (lines stacked close together)."""
    dets = sorted(dets, key=lambda d: d["box"][1])
    blocks = []
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        h = y1 - y0
        placed = False
        for b in blocks:
            bx0, by0, bx1, by1 = _union([l["box"] for l in b])
            lh = np.median([l["box"][3] - l["box"][1] for l in b])
            hov = min(x1, bx1) - max(x0, bx0)
            close = y0 - by1 < 0.9 * max(h, lh) and y1 > by0 - 0.9 * max(h, lh)
            similar = 0.6 < h / lh < 1.6
            if close and similar and hov > -0.5 * lh:
                b.append(d)
                placed = True
                break
        if not placed:
            blocks.append([d])
    out = []
    for b in blocks:
        b = sorted(b, key=lambda l: l["box"][1])
        out.append({"box": _union([l["box"] for l in b]), "lines": b,
                    "text": " ".join(l["text"] for l in b)})
    return out


@dataclass
class Caption:
    """A caption block that is visible from frame `start` to `end` (inclusive)."""
    id: int
    start: int
    end: int
    samples: dict = field(default_factory=dict)  # frame -> block dict (box, lines, text)
    text: str = ""
    style: dict = field(default_factory=dict)

    def block_at(self, f):
        """Interpolated block geometry at frame f (handles moving captions)."""
        ks = sorted(self.samples)
        if f <= ks[0]:
            return self.samples[ks[0]]
        if f >= ks[-1]:
            return self.samples[ks[-1]]
        i = np.searchsorted(ks, f)
        a, b = ks[i - 1], ks[i]
        if f == b:
            return self.samples[b]
        A, B = self.samples[a], self.samples[b]
        if len(A["lines"]) != len(B["lines"]):
            return A if f - a < b - f else B
        t = (f - a) / (b - a)
        lerp = lambda p, q: tuple(pp * (1 - t) + qq * t for pp, qq in zip(p, q))  # noqa: E731
        lines = [dict(la, box=lerp(la["box"], lb["box"])) for la, lb in zip(A["lines"], B["lines"])]
        return {"box": lerp(A["box"], B["box"]), "lines": lines, "text": A["text"]}

    def to_json(self, fps):
        b = self.samples[max(self.samples, key=lambda k: len(self.samples[k]["text"]))]
        return {"id": self.id, "start": round(self.start / fps, 2), "end": round((self.end + 1) / fps, 2),
                "text": self.text, "box": [int(v) for v in b["box"]], "lines": len(b["lines"]),
                "style": {k: v for k, v in self.style.items() if k not in ("mask",)}}


def _sim(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def track(frames, step=3, english_only=True, progress=None):
    """OCR every `step` frames, link blocks over time, refine start/end to the exact frame."""
    n = len(frames)
    samples = list(range(0, n, step))
    if samples[-1] != n - 1:
        samples.append(n - 1)
    caps, active, nid = [], [], 0
    det_cache = {}

    def blocks_at(f):
        if f not in det_cache:
            det_cache[f] = group_lines(detect(frames[f], english_only=english_only))
        return det_cache[f]

    for si, f in enumerate(samples):
        if progress:
            progress(si, len(samples))
        blocks = blocks_at(f)
        matched = set()
        for c in active:
            last = c.samples[max(c.samples)]
            best, bi = 0, -1
            for i, b in enumerate(blocks):
                if i in matched:
                    continue
                sc = _iou(last["box"], b["box"]) * 0.6 + _sim(last["text"], b["text"]) * 0.4
                if sc > best:
                    best, bi = sc, i
            if bi >= 0 and best > 0.45:
                c.samples[f] = blocks[bi]
                c.end = f
                c.miss = 0
                matched.add(bi)
            else:
                c.miss = getattr(c, "miss", 0) + 1
        for i, b in enumerate(blocks):
            if i not in matched:
                c = Caption(nid, f, f, {f: b})
                c.miss = 0
                nid += 1
                caps.append(c)
                active.append(c)
        active = [c for c in active if c.miss <= 2]  # tolerate 2 missed samples (blur, flashes)

    # refine boundaries frame-exactly using per-frame detection near the edges
    def present(c, f):
        ref = c.block_at(f)
        return any(_iou(ref["box"], b["box"]) > 0.3 and _sim(ref["text"], b["text"]) > 0.5
                   for b in blocks_at(f))

    for c in caps:
        f = c.start
        while f - 1 >= 0 and f - 1 > c.start - step and present(c, f - 1):
            f -= 1
        c.start = f
        f = c.end
        while f + 1 < n and f + 1 < c.end + step and present(c, f + 1):
            f += 1
        c.end = f
        c.text = max((s["text"] for s in c.samples.values()), key=len)
    # static captions: freeze geometry to the union box (OCR boxes jitter by 1-2px between
    # samples; a fixed mask keeps the removal temporally stable)
    for c in caps:
        ss = list(c.samples.values())
        nl = max(len(b["lines"]) for b in ss)
        full = [b for b in ss if len(b["lines"]) == nl]
        cen = np.array([[(b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2] for b in ss])
        lh = np.median([l["box"][3] - l["box"][1] for b in ss for l in b["lines"]])
        if np.ptp(cen[:, 0]) < 0.25 * lh and np.ptp(cen[:, 1]) < 0.25 * lh:
            lines = []
            for li in range(nl):
                bxs = [b["lines"][li]["box"] for b in full]
                best = max(full, key=lambda b: b["lines"][li]["score"])["lines"][li]
                lines.append(dict(best, box=_union(bxs)))
            frozen = {"box": _union([l["box"] for l in lines]), "lines": lines,
                      "text": max((b["text"] for b in ss), key=len)}
            c.samples = {k: frozen for k in c.samples}
    # drop flickery one-sample false positives
    caps = [c for c in caps if c.end - c.start >= 2 or len(c.samples) > 1]
    caps.sort(key=lambda c: (c.start, c.samples[min(c.samples)]["box"][1]))
    for i, c in enumerate(caps):
        c.id = i
    return caps


# ------------------------------------------------------------------ glyph masks
def glyph_mask(frame, box, pad_ratio=0.25):
    """Pixel mask of the text glyphs (incl. outline) inside a line box. Returns full-size uint8 mask."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box
    h = y1 - y0
    p = h * pad_ratio
    X0, Y0, X1, Y1 = int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(W, x1 + p)), int(min(H, y1 + p))
    crop = frame[Y0:Y1, X0:X1]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # which class is text? the one touching the crop border less
    border = np.concatenate([th[0], th[-1], th[:, 0], th[:, -1]])
    frac_white_border = (border > 0).mean()
    frac_white_all = (th > 0).mean()
    text_is_white = frac_white_border < frac_white_all
    m = th if text_is_white else 255 - th
    # remove big blobs connected to the border (background)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(nlab, bool)
    by0, by1 = y0 - Y0, y1 - Y0
    for i in range(1, nlab):
        x, y, w, hh, a = stats[i]
        touches = x == 0 or y == 0 or x + w >= m.shape[1] or y + hh >= m.shape[0]
        inside = y >= by0 - 0.15 * h and y + hh <= by1 + 0.15 * h  # glyphs live inside the OCR box
        keep[i] = not touches and inside and hh < h * 1.3 and a >= 3
    m = (keep[lab] * 255).astype(np.uint8)
    full = np.zeros((H, W), np.uint8)
    full[Y0:Y1, X0:X1] = m
    return full, text_is_white


def estimate_style(frame, block, frame_w):
    """Estimate color / outline / weight / alignment / flat background of a caption block."""
    H, W = frame.shape[:2]
    lines = block["lines"]
    fills, strokes, inks, weights, polar = [], [], [], [], []
    for l in lines:
        m, white = glyph_mask(frame, l["box"])
        polar.append(white)
        if m.sum() == 0:
            continue
        core = cv2.erode(m, np.ones((3, 3), np.uint8))
        px = frame[core > 0] if core.sum() else frame[m > 0]
        fills.append(np.median(px, 0))
        h = l["box"][3] - l["box"][1]
        k = max(2, int(round(h * 0.035)))  # just outside the glyph edge, where an outline would be
        ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) & \
            ~cv2.dilate(m, np.ones((3, 3), np.uint8))
        rp = frame[ring > 0]
        if len(rp):
            strokes.append((np.median(rp, 0), np.std(rp.astype(np.float32), 0).mean()))
        # letter height = tall percentile of glyph component heights (robust to stray blobs)
        nl, _, cst, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        hs = [cst[i, cv2.CC_STAT_HEIGHT] for i in range(1, nl) if cst[i, cv2.CC_STAT_HEIGHT] > 0.3 * h]
        inks.append(float(np.percentile(hs, 85)) if hs else h * 0.75)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        weights.append(2 * np.percentile(dt[m > 0], 90) / max(1, inks[-1]))
    fill = np.median(fills, 0) if fills else np.array([255, 255, 255])
    style = {"fill_bgr": [int(v) for v in fill]}
    lum = lambda c: 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]  # noqa: E731
    # outline: ring around glyphs is uniform and strongly contrasting
    stroke = None
    if strokes:
        col = np.median([s[0] for s in strokes], 0)
        sd = np.median([s[1] for s in strokes])
        if abs(lum(col) - lum(fill)) > 90 and sd < 40:
            stroke = col
    # flat background around the block (white/black caption bar)
    bx0, by0, bx1, by1 = block["box"]
    lh = np.median([l["box"][3] - l["box"][1] for l in lines])
    pad = int(lh * 0.6)
    X0, Y0, X1, Y1 = int(max(0, bx0 - pad)), int(max(0, by0 - pad)), int(min(W, bx1 + pad)), int(min(H, by1 + pad))
    outer = np.zeros((H, W), np.uint8)
    outer[Y0:Y1, X0:X1] = 255
    inner = np.zeros((H, W), np.uint8)
    inner[int(max(0, by0 - pad * .4)):int(min(H, by1 + pad * .4)), int(max(0, bx0 - pad * .4)):int(min(W, bx1 + pad * .4))] = 255
    rp = frame[(outer > 0) & (inner == 0)].astype(np.float32)
    flat = bool(len(rp) and rp.std(0).mean() < 7)
    style["flat_bg"] = flat
    style["bg_bgr"] = [int(v) for v in np.median(rp, 0)] if len(rp) else None
    if flat:  # extent of the solid caption bar (Hebrew must fit inside it)
        bg = np.array(style["bg_bgr"], np.float32)
        def uniform_row(y):
            r = frame[y, int(bx0):int(bx1)].astype(np.float32)
            return np.abs(r - bg).max(1).mean() < 12 if y not in range(int(by0), int(by1) + 1) else True
        def uniform_col(x):
            c = frame[int(by0):int(by1), x].astype(np.float32)
            return np.abs(c - bg).max(1).mean() < 12 or bx0 <= x <= bx1
        yt = int(by0)
        while yt > 0 and (uniform_row(yt - 1) or by0 <= yt - 1):
            yt -= 1
        yb = int(by1)
        while yb < H - 1 and uniform_row(yb + 1):
            yb += 1
        xl = int(bx0)
        while xl > 0 and uniform_col(xl - 1):
            xl -= 1
        xr = int(bx1)
        while xr < W - 1 and uniform_col(xr + 1):
            xr += 1
        style["bar"] = [xl, yt, xr, yb]
    # if the "stroke" is really just a flat background, it's not an outline
    if stroke is not None and flat and np.abs(stroke - np.median(rp, 0)).mean() < 20:
        stroke = None
    style["stroke_bgr"] = [int(v) for v in stroke] if stroke is not None else None
    w = float(np.median(weights)) if weights else 0.15
    style["weight_ratio"] = round(w, 3)
    style["weight"] = 900 if (w > 0.2 or stroke is not None) else 800 if w > 0.16 else 700 if w > 0.13 else 600 if w > 0.1 else 500
    style["ink_h"] = float(np.median(inks)) if inks else float(lh)
    style["line_h"] = float(lh)
    style["all_caps"] = all(t.upper() == t for t in (l["text"] for l in lines))
    # alignment
    cxs = [(l["box"][0] + l["box"][2]) / 2 for l in lines]
    lefts = [l["box"][0] for l in lines]
    rights = [l["box"][2] for l in lines]
    bcx = (bx0 + bx1) / 2
    if len(lines) > 1:
        sd_c, sd_l, sd_r = np.std(cxs), np.std(lefts), np.std(rights)
        align = ["center", "left", "right"][int(np.argmin([sd_c * 0.8, sd_l, sd_r]))]
    else:
        align = "center" if abs(bcx - frame_w / 2) < 0.08 * frame_w else ("left" if bcx < frame_w / 2 else "right")
    style["align"] = align
    style["family"] = "rubik" if stroke is not None else "heebo"
    if stroke is None and not flat:
        style["shadow"] = True  # text directly over video, no outline: add soft shadow for legibility
    return style
