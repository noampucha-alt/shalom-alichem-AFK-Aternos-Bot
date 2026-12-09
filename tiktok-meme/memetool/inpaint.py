"""Text removal: flat-color fill where the background is a solid bar, LaMa (big-lama ONNX)
everywhere else, at NATIVE resolution (tiled 512x512 windows - no down/up-scaling smear),
with temporal reuse so static backgrounds don't flicker, and grain matching so the filled area
has the same noise texture as its surroundings.
"""
import cv2
import numpy as np

from .config import MODELS

TILE = 512


class Lama:
    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        path = MODELS / "lama_fp32.onnx"
        if not path.exists():
            raise SystemExit("LaMa model missing - run: python meme.py setup")
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def __call__(self, img_bgr, mask):
        """img 512x512 BGR uint8, mask 512x512 uint8 (255 = fill). Returns BGR uint8."""
        x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255
        m = (mask > 127).astype(np.float32)[None, None]
        y = self.s.run(None, {"image": x, "mask": m})[0][0].transpose(1, 2, 0)
        if y.max() <= 1.5:
            y = y * 255
        return cv2.cvtColor(y.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


_LAMA = None


def lama():
    global _LAMA
    if _LAMA is None:
        _LAMA = Lama()
    return _LAMA


def _ring(mask, inner=3, outer=12):
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner + 1, 2 * inner + 1))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer + 1, 2 * outer + 1))
    return cv2.dilate(mask, k2) & ~cv2.dilate(mask, k1)


def flat_fill(frame, mask, grow=7):
    """If the area around the mask is a solid color / smooth gradient (caption bars), fill it
    analytically. The mask is grown first so anti-aliased glyph edges and compression halos
    around the letters are removed too. Returns (filled frame, used mask) or None."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    big = cv2.dilate(mask, k)
    ring = _ring(big, 1, 8)
    ys, xs = np.nonzero(ring)
    if len(ys) < 50:
        return None
    px = frame[ys, xs].astype(np.float32)
    med = np.median(px, 0)
    dev = np.abs(px - med).max(1)
    if (dev < 9).mean() > 0.97 and np.percentile(dev, 90) < 5:
        out = frame.copy()
        out[big > 0] = med.astype(np.uint8)
        return out, big
    # smooth gradient: least-squares plane per channel
    A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, px, rcond=None)
    resid = np.abs(px - A @ coef).max(1)
    if (resid < 9).mean() > 0.97 and np.percentile(resid, 90) < 5:
        my, mx = np.nonzero(big)
        out = frame.copy()
        out[my, mx] = (np.stack([mx, my, np.ones_like(mx)], 1).astype(np.float32) @ coef).clip(0, 255).astype(np.uint8)
        return out, big
    return None


def _windows(x0, y0, x1, y1, W, H, tile=TILE, ctx=96, min_ctx=28):
    """Tile windows (top-left corners) covering the mask bbox with context.
    One window whenever the mask fits with at least `min_ctx` px of context (fast path)."""
    if x1 - x0 <= tile - 2 * min_ctx and y1 - y0 <= tile - 2 * min_ctx:
        return [(int(np.clip((x0 + x1) / 2 - tile / 2, 0, max(0, W - tile))),
                 int(np.clip((y0 + y1) / 2 - tile / 2, 0, max(0, H - tile))))]
    stride = tile - 2 * ctx
    xs = [int(np.clip((x0 + x1) / 2 - tile / 2, 0, max(0, W - tile)))] if x1 - x0 <= stride else \
        [int(np.clip(x, 0, max(0, W - tile))) for x in np.arange(x0 - ctx, x1 - ctx, stride)]
    ys = [int(np.clip((y0 + y1) / 2 - tile / 2, 0, max(0, H - tile)))] if y1 - y0 <= stride else \
        [int(np.clip(y, 0, max(0, H - tile))) for y in np.arange(y0 - ctx, y1 - ctx, stride)]
    return [(x, y) for y in ys for x in xs]


def lama_fill(frame, mask):
    H, W = frame.shape[:2]
    work, m = frame.copy(), mask.copy()
    # frames smaller than a tile: reflect-pad up to 512
    ph, pw = max(0, TILE - H), max(0, TILE - W)
    if ph or pw:
        work = cv2.copyMakeBorder(work, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    HH, WW = work.shape[:2]
    ys, xs = np.nonzero(m)
    scale = 1.0
    if len(ys) and (ys.max() - ys.min()) > 380:   # giant text: work on a downscaled copy
        scale = 380 / (ys.max() - ys.min())
    if scale < 1:
        small = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sm = (cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
        filled = lama_fill(small, sm)
        up = cv2.resize(filled, (WW, HH), interpolation=cv2.INTER_CUBIC)
        out = work.copy()
        out[m > 0] = up[m > 0]
        return out[:H, :W]
    ys, xs = np.nonzero(m)
    if not len(ys):
        return frame
    for (x, y) in _windows(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, WW, HH):
        mm = m[y:y + TILE, x:x + TILE]
        if not mm.any():
            continue
        res = lama()(work[y:y + TILE, x:x + TILE], mm)
        sel = mm > 0
        work[y:y + TILE, x:x + TILE][sel] = res[sel]
        m[y:y + TILE, x:x + TILE][sel] = 0
    return work[:H, :W]


def noise_sigma(frame, region):
    """Estimate sensor/film grain level (std of high-frequency) in a region mask."""
    g = frame.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.2)
    v = hp[region > 0]
    return float(np.median(np.abs(v - np.median(v, 0)), 0).mean() * 1.4826) if len(v) else 0.0


class TemporalInpainter:
    """Removes text in a sequence of frames, consistently over time.

    - solid bars: analytic flat fill (exact, instant)
    - video backgrounds: LaMa on a KEYFRAME, then for following frames the keyframe's fill is
      warped with the background motion (optical flow around the caption -> similarity transform).
      A new keyframe is generated only when the warp no longer matches the real surroundings.
      -> no frame-to-frame hallucination flicker, ~10-20x fewer LaMa calls.
    - fresh grain is added every frame so the filled area 'breathes' like the real footage.
    """

    def __init__(self, max_err=4.0, max_age=90, seed=0):
        self.kf = {}
        self.max_err, self.max_age = max_err, max_age
        self.rng = np.random.default_rng(seed)
        self.stats = {"flat": 0, "lama": 0, "warp": 0}

    def _region(self, mask, shape, margin=72):
        ys, xs = np.nonzero(mask)
        H, W = shape[:2]
        return (max(0, xs.min() - margin), max(0, ys.min() - margin), min(W, xs.max() + 1 + margin), min(H, ys.max() + 1 + margin))

    def _try_warp(self, kf, frame, mask, R):
        x0, y0, x1, y1 = R
        cur = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        pts = kf["pts"]
        if pts is None or len(pts) < 10:
            return None
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(kf["gray"], cur, pts, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 10:
            return None
        A, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if A is None or inl.sum() < 8:
            return None
        sc = np.sqrt(abs(np.linalg.det(A[:, :2])))
        if abs(sc - 1) > 0.18:
            return None
        warped = cv2.warpAffine(kf["fill"], A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = mask[y0:y1, x0:x1]
        band = _ring(m, 2, 10) > 0
        if band.sum() < 30:
            return None
        # compare denoised versions (grain alone would otherwise look like a mismatch)
        wb = cv2.GaussianBlur(warped, (0, 0), 1.6).astype(np.float32)
        cb = cv2.GaussianBlur(frame[y0:y1, x0:x1], (0, 0), 1.6).astype(np.float32)
        err = np.abs(wb[band] - cb[band]).mean()
        if err > self.max_err:
            return None
        return warped

    def __call__(self, frame, mask, key=0):
        """frame BGR, mask uint8 (255 = text to remove). key: caption id (separate history)."""
        if not mask.any():
            return frame
        ff = flat_fill(frame, mask)
        if ff is not None:
            filled, mask = ff
            self.stats["flat"] += 1
            return self._paste(frame, filled, mask)
        R = self._region(mask, frame.shape)
        x0, y0, x1, y1 = R
        kf = self.kf.get(key)
        region = None
        if kf is not None and kf["R"] == R and np.array_equal(kf["mask"], mask[y0:y1, x0:x1]) and kf["age"] < self.max_age:
            region = self._try_warp(kf, frame, mask, R)
            if region is not None:
                kf["age"] += 1
                self.stats["warp"] += 1
        if region is None:
            region = lama_fill(frame, mask)[y0:y1, x0:x1].copy()
            # LaMa copies some grain from the context; smooth it inside the hole, fresh grain is added per frame
            mm = mask[y0:y1, x0:x1] > 0
            region[mm] = cv2.bilateralFilter(region, 5, 18, 3)[mm]
            self.stats["lama"] += 1
            g = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            m = mask[y0:y1, x0:x1]
            feat_mask = (cv2.dilate(m, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8) * 255  # real background only
            pts = cv2.goodFeaturesToTrack(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), 250, 0.01, 6, mask=feat_mask)
            self.kf[key] = {"R": R, "mask": m.copy(), "fill": region, "age": 0, "pts": pts,
                            "gray": cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY),
                            "sigma": self._missing_grain(frame, region, mask, R)}
        filled = frame.copy()
        m = mask[y0:y1, x0:x1] > 0
        reg = region.astype(np.float32)
        sig = self.kf[key]["sigma"]
        if sig > 0.6:  # fresh grain each frame, matched to the footage
            n = self.rng.normal(0, sig, reg.shape[:2]).astype(np.float32)
            reg = reg + n[..., None]
        filled[y0:y1, x0:x1][m] = reg.clip(0, 255).astype(np.uint8)[m]
        return self._paste(frame, filled, mask)

    @staticmethod
    def _missing_grain(frame, region, mask, R):
        """Grain to add = what the surroundings have minus what the fill already has.
        Measured as the temporal-free high-frequency floor (10th-pct local std) so image
        texture/edges don't count as grain."""
        x0, y0, x1, y1 = R
        def floor_sigma(img, sel):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
            loc = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 3))
            v = loc[sel]
            return float(np.percentile(v, 30)) if v.size > 30 else 0.0
        m = mask[y0:y1, x0:x1]
        ring = _ring(m, 10, 26) > 0
        hole = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0
        s_env = floor_sigma(frame[y0:y1, x0:x1], ring)
        s_fill = floor_sigma(region, hole)
        return float(np.sqrt(max(0.0, s_env ** 2 - s_fill ** 2)))

    @staticmethod
    def _paste(frame, filled, mask):
        """Feathered paste: soft ~2px edge inside the (already padded) mask."""
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = max(0, xs.min() - 4), max(0, ys.min() - 4), xs.max() + 5, ys.max() + 5
        sl = (slice(y0, y1), slice(x0, x1))
        mk = mask[sl]
        a = cv2.GaussianBlur((mk > 0).astype(np.float32), (0, 0), 1.2)
        a = np.maximum(a, (cv2.erode(mk, np.ones((3, 3), np.uint8)) > 0).astype(np.float32))[..., None]
        out = frame.copy()
        out[sl] = (filled[sl].astype(np.float32) * a + frame[sl].astype(np.float32) * (1 - a) + 0.5).astype(np.uint8)
        return out
