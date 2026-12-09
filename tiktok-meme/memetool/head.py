"""Meme-style head replacement (flat cutout sticker, NOT a deepfake).

1. Source face image -> rembg (BiRefNet-portrait) cutout, trimmed at the neck.
2. Target video -> MediaPipe FaceLandmarker (478 3D landmarks) every frame:
   face center, roll, pitch/yaw-invariant 3D face height.
3. Trajectories are gap-filled and smoothed (zero-phase, per shot) -> no jitter.
4. MediaPipe selfie-multiclass segmentation finds the ORIGINAL head (hair + face skin);
   the paste is scaled up per frame until the original head no longer peeks out.
"""
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import atexit  # noqa: E402
import hashlib  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d, maximum_filter1d  # noqa: E402

from .config import MODELS, OUT  # noqa: E402
from .videoio import read_rgba  # noqa: E402

TOP, CHIN = 10, 152
_LM = _SEG = None


def _mp():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    return mp, BaseOptions, vision


def landmarker():
    global _LM
    if _LM is None:
        mp, BaseOptions, vision = _mp()
        opt = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_faces=4,
            min_face_detection_confidence=0.35, min_face_presence_confidence=0.35)
        _LM = vision.FaceLandmarker.create_from_options(opt)
        atexit.register(_LM.close)
    return _LM


def segmenter():
    global _SEG
    if _SEG is None:
        mp, BaseOptions, vision = _mp()
        opt = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "selfie_multiclass.tflite")),
            running_mode=vision.RunningMode.IMAGE, output_category_mask=True, output_confidence_masks=False)
        _SEG = vision.ImageSegmenter.create_from_options(opt)
        atexit.register(_SEG.close)
    return _SEG


def _detect_raw(bgr):
    mp, _, _ = _mp()
    h, w = bgr.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    r = landmarker().detect(img)
    out = []
    for lms in r.face_landmarks:
        p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms], np.float32)
        out.append(p)
    return out


def detect_faces(bgr, hint_box=None, search=True):
    """Landmarks (N,478,3) in pixel coords. Tries a zoomed crop around `hint_box` first
    (small / distant faces), then the full frame."""
    H, W = bgr.shape[:2]
    if hint_box is not None:
        x0, y0, x1, y1 = hint_box
        cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 2.4
        X0, Y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        X1, Y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        if X1 - X0 > 20 and Y1 - Y0 > 20 and (X1 - X0) < W * 0.8:
            crop = bgr[Y0:Y1, X0:X1]
            k = 480 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
            faces = _detect_raw(crop)
            if faces:
                return [f / np.float32([k, k, k]) + np.float32([X0, Y0, 0]) for f in faces]
    faces = _detect_raw(bgr)
    if not faces and max(H, W) > 1400:
        k = 1280 / max(H, W)
        faces = [f / k for f in _detect_raw(cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))]
    if not faces and search:
        faces = _window_search(bgr)
    return faces


def _window_search(bgr):
    """Multi-scale sliding windows: finds profiles / partly covered faces the
    full-frame detector misses."""
    H, W = bgr.shape[:2]
    for frac in (0.7, 0.5, 0.35):
        side = int(min(H, W) * frac)
        step = side // 2
        for y in range(0, max(1, H - side + 1), step):
            for x in range(0, max(1, W - side + 1), step):
                crop = bgr[y:y + side, x:x + side]
                k = 480 / side
                found = _detect_raw(cv2.resize(crop, None, fx=k, fy=k,
                                               interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA))
                if found:
                    return [f / np.float32([k, k, k]) + np.float32([x, y, 0]) for f in found]
    return []


def face_params(p):
    """Center (midline), roll (rad), 3D face height, bbox from 478 landmarks."""
    top, chin = p[TOP], p[CHIN]
    v = top[:2] - chin[:2]
    roll = np.arctan2(v[0], -v[1])           # 0 = upright
    fh = float(np.linalg.norm(top - chin))  # 3D: invariant to pitch/yaw
    c = (top[:2] + chin[:2]) / 2
    x0, y0 = p[:, :2].min(0)
    x1, y1 = p[:, :2].max(0)
    return {"cx": float(c[0]), "cy": float(c[1]), "roll": float(roll), "fh": fh,
            "box": (float(x0), float(y0), float(x1), float(y1))}


# ------------------------------------------------------------------ source cutout
def prepare_cutout(face_path, neck=0.12, model=None, cache=True):
    """Return dict(rgba, params) - head-only cutout of the face image."""
    from .config import REMBG_MODEL, REMBG_FALLBACK
    src = read_rgba(face_path)
    key = hashlib.md5(open(face_path, "rb").read()).hexdigest()[:12] + f"_{neck:.2f}"
    cpath = OUT / "cache" / f"cutout_{key}.png"
    bgr = src[:, :, :3].copy()
    faces = detect_faces(bgr)
    if not faces:
        raise SystemExit(f"No face found in {face_path} - use a clearer, larger portrait.")
    p = max(faces, key=lambda f: face_params(f)["fh"])
    fp = face_params(p)
    if cache and cpath.exists():
        rgba = read_rgba(cpath)
    else:
        has_alpha = src[:, :, 3].min() < 250
        if has_alpha:
            alpha = src[:, :, 3]
        else:
            from rembg import new_session, remove
            from PIL import Image
            try:
                sess = new_session(model or REMBG_MODEL)
            except Exception:  # noqa: BLE001
                sess = new_session(REMBG_FALLBACK)
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            alpha = np.array(remove(pil, session=sess, only_mask=True, post_process_mask=False))
        # cut at the neck: keep everything "above" a line perpendicular to the face axis
        H, W = alpha.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ax = np.array([np.sin(fp["roll"]), -np.cos(fp["roll"])], np.float32)  # face "up" direction
        chin = p[CHIN, :2]
        d = (xx - chin[0]) * ax[0] + (yy - chin[1]) * ax[1]  # signed distance along face axis
        lat = (xx - chin[0]) * -ax[1] + (yy - chin[1]) * ax[0]  # sideways distance from the chin
        cut = fp["fh"] * neck
        # curved cut that rises at the sides (follows the jaw, drops collar/shoulders)
        d = d - 0.5 * lat ** 2 / fp["fh"]
        feather = max(2.0, fp["fh"] * 0.035)
        keep = np.clip((d + cut) / feather + 0.5, 0, 1)
        # also drop far-away blobs (shoulders/hands extending sideways)
        r = np.hypot(xx - fp["cx"], (yy - fp["cy"]) * 0.8)
        keep *= np.clip((fp["fh"] * 1.6 - r) / feather + 0.5, 0, 1)
        a = (alpha.astype(np.float32) * keep).clip(0, 255).astype(np.uint8)
        # keep only the largest connected component (the head)
        nl, lab, st, _ = cv2.connectedComponentsWithStats((a > 30).astype(np.uint8))
        if nl > 2:
            big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
            a = np.where(cv2.dilate((lab == big).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, a, 0).astype(np.uint8)
        rgba = np.dstack([bgr, a])
        ys, xs = np.nonzero(a > 4)
        m = int(fp["fh"] * 0.1)
        y0, y1, x0, x1 = max(0, ys.min() - m), min(H, ys.max() + m), max(0, xs.min() - m), min(W, xs.max() + m)
        rgba = rgba[y0:y1, x0:x1]
        if cache:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cpath), rgba)
    # recompute landmarks on the (cropped) cutout so params are in its coordinates
    faces = detect_faces(np.ascontiguousarray(rgba[:, :, :3]))
    p = max(faces, key=lambda f: face_params(f)["fh"]) if faces else None
    if p is None:
        raise SystemExit("Face not found on cutout - try --neck 0.2 or another photo.")
    params = face_params(p)
    a = rgba[:, :, 3].astype(np.float64)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    params["hx"], params["hy"] = float((a * xx).sum() / a.sum()), float((a * yy).sum() / a.sum())
    return {"rgba": rgba, "params": params}


# ------------------------------------------------------------------ target analysis
def head_region_mask(frame, fp, seg_cache=None):
    """Original head pixels (hair + face skin) near the tracked face, uint8 0/255."""
    mp, _, _ = _mp()
    H, W = frame.shape[:2]
    R = fp["fh"] * 1.7
    X0, Y0 = int(max(0, fp["cx"] - R)), int(max(0, fp["cy"] - R * 1.1))
    X1, Y1 = int(min(W, fp["cx"] + R)), int(min(H, fp["cy"] + R))
    crop = frame[Y0:Y1, X0:X1]
    if crop.size == 0:
        return np.zeros((H, W), np.uint8)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    cm = segmenter().segment(img).category_mask.numpy_view()
    cm = cm[:, :, 0] if cm.ndim == 3 else cm
    cm = cv2.resize(cm, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    head = ((cm == 1) | (cm == 3)).astype(np.uint8)
    # only above the chin (+ a bit), so neck/arms/body skin don't count
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    ax = np.array([np.sin(fp["roll"]), -np.cos(fp["roll"])], np.float32)
    chin_x = fp["cx"] - ax[0] * fp["fh"] / 2
    chin_y = fp["cy"] - ax[1] * fp["fh"] / 2
    d = (xx - chin_x) * ax[0] + (yy - chin_y) * ax[1]
    head &= (d > -fp["fh"] * 0.08).astype(np.uint8)
    r = np.hypot(xx - fp["cx"], yy - fp["cy"])
    head &= (r < fp["fh"] * 1.3).astype(np.uint8)
    # keep the component touching the face center
    nl, lab = cv2.connectedComponents(head)
    full = np.zeros((H, W), np.uint8)
    if nl > 1:
        cx, cy = int(fp["cx"] - X0), int(fp["cy"] - Y0)
        cy, cx = np.clip(cy, 0, head.shape[0] - 1), np.clip(cx, 0, head.shape[1] - 1)
        ids = np.unique(lab[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4])
        ids = ids[ids > 0]
        if len(ids):
            keepm = np.isin(lab, ids)
            full[Y0:Y1, X0:X1] = keepm.astype(np.uint8) * 255
        else:
            full[Y0:Y1, X0:X1] = head * 255
    return full


def scene_cuts(frames, thresh=38.0):
    cuts, prev = [], None
    for i, f in enumerate(frames):
        s = cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and np.abs(s - prev).mean() > thresh:
            cuts.append(i)
        prev = s
    return cuts


OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
        176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def skin_score(frame, lm):
    """Fraction of the landmark face outline that the segmenter calls face skin.
    Real faces ~0.6-0.9; false detections on ears/hair/hands are much lower."""
    mp, _, _ = _mp()
    H, W = frame.shape[:2]
    pts = lm[OVAL, :2]
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    pad = int(0.25 * max(x1 - x0, y1 - y0))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return 0.0
    crop = np.ascontiguousarray(cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB))
    cm = segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).category_mask.numpy_view()
    cm = cm[:, :, 0] if cm.ndim == 3 else cm
    cm = cv2.resize(cm, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
    hull = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull((pts - [X0, Y0]).astype(np.int32)), 1)
    inside = hull > 0
    return float((cm[inside] == 3).mean()) if inside.any() else 0.0


def _agree(a, b):
    r = a["fh"] / max(b["fh"], 1e-3)
    d = np.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])
    return 0.7 < r < 1.43 and d < 0.6 * max(a["fh"], b["fh"])


def track_target(frames, pick="largest", progress=None, min_skin=0.3, window=20):
    """Per-frame face params for the target person (None where not found).
    Candidates are validated by skin score, then by temporal agreement with their neighbours."""
    raw, prev, misses = [], None, 0
    for i, f in enumerate(frames):
        if progress and i % 10 == 0:
            progress(i, len(frames))
        cands = []
        if prev is not None:
            cands += detect_faces(f, prev["box"], search=False)
        cands += _detect_raw(f)
        if not cands and (prev is not None or misses % 6 == 0):
            cands += _window_search(f)
        ps = []
        for lm in cands:
            q = face_params(lm)
            if any(_agree(q, z) and abs(q["cx"] - z["cx"]) < 0.1 * q["fh"] for z in ps):
                continue  # duplicate of a candidate we already have
            q["skin"] = skin_score(f, lm)
            if q["skin"] >= min_skin:
                ps.append(q)
        if not ps:
            raw.append(None)
            misses += 1
            continue
        misses = 0
        if prev is not None and any(_agree(q, prev) for q in ps):
            c = min((q for q in ps if _agree(q, prev)),
                    key=lambda q: np.hypot(q["cx"] - prev["cx"], q["cy"] - prev["cy"]))
        elif pick == "left":
            c = min(ps, key=lambda q: q["cx"])
        elif pick == "right":
            c = max(ps, key=lambda q: q["cx"])
        else:
            c = max(ps, key=lambda q: q["fh"] * (0.5 + q["skin"]))
        raw.append(c)
        prev = c
    # temporal consensus: drop detections that disagree with most of their neighbours
    out = list(raw)
    for i, c in enumerate(raw):
        if c is None:
            continue
        nb = [raw[j] for j in range(max(0, i - window), min(len(raw), i + window + 1)) if j != i and raw[j]]
        if len(nb) >= 4:
            sup = sum(z["fh"] for z in nb if _agree(c, z))
            tot = sum(z["fh"] for z in nb)
            if sup < 0.45 * tot:
                out[i] = None
    return out


def smooth_track(track, cuts, n, max_gap=12, long_gap=60, edge_hold=20, sigma_pos=1.6, sigma_size=2.5, sigma_roll=2.5):
    """Gap-fill + zero-phase smoothing per shot. Returns list of params or None (+ visibility)."""
    seg_bounds = [0] + sorted(set(c for c in cuts if 0 < c < n)) + [n]
    out = [None] * n
    for s0, s1 in zip(seg_bounds[:-1], seg_bounds[1:]):
        idx = [i for i in range(s0, s1) if track[i] is not None]
        if not idx:
            continue
        keys = ["cx", "cy", "fh", "roll"]
        arr = {k: np.array([track[i][k] for i in idx], np.float64) for k in keys}
        arr["roll"] = np.unwrap(arr["roll"])
        # runs separated by gaps longer than max_gap are independent
        runs, cur = [], [0]
        for j in range(1, len(idx)):
            gap = idx[j] - idx[j - 1]
            a, b = track[idx[j - 1]], track[idx[j]]
            # long gaps are bridged only when both ends agree (same face, same shot)
            if gap > max_gap and not (gap <= long_gap and _agree(a, b)):
                runs.append(cur)
                cur = []
            cur.append(j)
        runs.append(cur)
        for run in runs:
            fi = np.array([idx[j] for j in run])
            full = np.arange(fi[0], fi[-1] + 1)
            vals = {k: np.interp(full, fi, arr[k][run]) for k in keys}
            # robust: median-filter spikes (mis-detections) before Gaussian smoothing
            for k in keys:
                v = vals[k]
                if len(v) >= 5:
                    med = np.array([np.median(v[max(0, i - 2):i + 3]) for i in range(len(v))])
                    dev = np.abs(v - med)
                    thr = 3 * np.median(dev) + (0.08 * np.median(vals["fh"]) if k != "roll" else 0.06)
                    v = np.where(dev > thr, med, v)
                sig = {"cx": sigma_pos, "cy": sigma_pos, "fh": sigma_size, "roll": sigma_roll}[k]
                vals[k] = gaussian_filter1d(v, sig, mode="nearest") if len(v) > 2 else v
            for j, f in enumerate(full):
                out[f] = {k: float(vals[k][j]) for k in keys}
            # hold at shot edges (detector often needs a few frames to lock on)
            if run is runs[0] and fi[0] - s0 <= edge_hold:
                for f in range(s0, fi[0]):
                    out[f] = dict(out[fi[0]])
            if run is runs[-1] and s1 - 1 - fi[-1] <= edge_hold:
                for f in range(fi[-1] + 1, s1):
                    out[f] = dict(out[fi[-1]])
    return out


# ------------------------------------------------------------------ compositing
HEAD_UP = 0.13  # target head center sits this far (x face height) above the face center (hair/skull)


def head_center(p):
    ax = np.array([np.sin(p["roll"]), -np.cos(p["roll"])])
    return np.array([p["cx"], p["cy"]]) + ax * HEAD_UP * p["fh"]


def _affine(src_p, dst_p, scale_mul):
    """Similarity transform: source head centroid -> target head center, size from 3D face height."""
    s = dst_p["fh"] / src_p["fh"] * scale_mul
    ang = dst_p["roll"] - src_p["roll"]
    c, si = np.cos(ang) * s, np.sin(ang) * s
    M = np.array([[c, -si, 0], [si, c, 0]], np.float64)
    src_c = np.array([src_p.get("hx", src_p["cx"]), src_p.get("hy", src_p["cy"])])
    M[:, 2] = head_center(dst_p) - M[:, :2] @ src_c
    return M, s


class HeadPaster:
    def __init__(self, cutout, scale=1.12, lift=0.0, shadow=0.45, outline=0, mirror=False):
        rgba = cutout["rgba"]
        self.p = dict(cutout["params"])
        if mirror:
            rgba = rgba[:, ::-1].copy()
            self.p["cx"] = rgba.shape[1] - 1 - self.p["cx"]
            self.p["hx"] = rgba.shape[1] - 1 - self.p["hx"]
            self.p["roll"] = -self.p["roll"]
        self.rgba = rgba
        self.scale, self.lift, self.shadow, self.outline = scale, lift, shadow, outline
        self._pyr = {}

    def _src_at(self, s):
        """Pre-shrunk cutout (area-filtered) for big down-scales -> no aliasing."""
        if s >= 0.75:
            return self.rgba, 1.0
        k = round(min(1.0, s * 1.3) * 20) / 20
        k = max(k, 0.05)
        if k not in self._pyr:
            a = self.rgba[:, :, 3:4].astype(np.float32) / 255
            pm = np.dstack([self.rgba[:, :, :3] * a, a * 255])
            r = cv2.resize(pm, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            aa = np.clip(r[:, :, 3:4] / 255, 1e-6, 1)
            self._pyr[k] = np.dstack([r[:, :, :3] / aa, r[:, :, 3:4]]).clip(0, 255).astype(np.uint8)
        return self._pyr[k], k

    def warp(self, dst_p, shape, scale_mul=1.0, alpha_only=False):
        H, W = shape[:2]
        d = dict(dst_p)
        ax = np.array([np.sin(d["roll"]), -np.cos(d["roll"])])
        d["cx"] += ax[0] * self.lift * d["fh"]
        d["cy"] += ax[1] * self.lift * d["fh"]
        M, s = _affine(self.p, d, self.scale * scale_mul)
        src, k = self._src_at(s)
        if k != 1.0:
            M = M.copy()
            M[:, :2] /= k
        if alpha_only:
            return cv2.warpAffine(src[:, :, 3], M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        a = src[:, :, 3:4].astype(np.float32) / 255
        pm = np.dstack([src[:, :, :3].astype(np.float32) * a, a])
        w = cv2.warpAffine(pm, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        al = np.clip(w[:, :, 3], 0, 1)
        return w[:, :, :3], al, s

    def composite(self, frame, dst_p, scale_mul=1.0, opacity=1.0):
        rgb_pm, al, s = self.warp(dst_p, frame.shape, scale_mul)
        al = al * opacity
        rgb_pm = rgb_pm * opacity
        out = frame.astype(np.float32)
        fh = dst_p["fh"] * self.scale * scale_mul
        if self.outline:
            r = max(1, int(fh * self.outline))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            ol = cv2.GaussianBlur(cv2.dilate(al, k), (0, 0), 0.8)
            out = out * (1 - ol[..., None]) + 255 * ol[..., None]
        if self.shadow > 0:
            off = fh * 0.03
            M = np.float32([[1, 0, off * 0.6], [0, 1, off]])
            sh = cv2.warpAffine(al, M, (frame.shape[1], frame.shape[0]))
            sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, fh * 0.035)) * self.shadow
            out = out * (1 - sh[..., None])
        out = rgb_pm + out * (1 - al[..., None])
        return out.clip(0, 255).astype(np.uint8), al


def plan(frames, cutout, scale=1.12, lift=0.0, pick="largest", max_mult=1.55, peek_tol=0.006,
         mirror=False, progress=None):
    """Analyse the clip: track, smooth, and compute per-frame anti-peek scale.
    Returns dict(track=[params|None], scale_mul=[float], peek=[float], cuts=[...])."""
    n = len(frames)
    raw = track_target(frames, pick, progress)
    cuts = scene_cuts(frames)
    sm = smooth_track(raw, cuts, n)
    paster = HeadPaster(cutout, scale, lift, mirror=mirror)
    mults = np.ones(n)
    peek = np.zeros(n)
    cands = [c for c in (1.0, 1.06, 1.12, 1.2, 1.3, 1.42, 1.55, 1.7) if c <= max_mult]
    for i in range(n):
        if sm[i] is None:
            continue
        if progress and i % 10 == 0:
            progress(n + i, 2 * n)
        f = frames[i]
        k = min(1.0, 640 / max(f.shape[:2]))
        small = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else f
        sp = {kk: (v * k if kk in ("cx", "cy", "fh") else v) for kk, v in sm[i].items()}
        hm = head_region_mask(small, sp) > 0
        tot = hm.sum()
        if tot < 30:
            continue
        for c in cands:
            al = paster.warp(sp, small.shape, c, alpha_only=True)
            frac = (hm & (al < 128)).sum() / tot
            mults[i], peek[i] = c, frac
            if frac <= peek_tol:
                break
    # smooth the scale so it never "pumps": grow early (max-filter), ease (gaussian)
    vis = np.array([t is not None for t in sm])
    if vis.any():
        m2 = maximum_filter1d(mults, 9)
        m2 = gaussian_filter1d(m2, 3)
        mults = np.maximum(m2, mults * 0.985)
    return {"track": sm, "raw": raw, "scale_mul": mults.tolist(), "peek": peek.tolist(), "cuts": cuts}


def restore_text(out, orig, text_mask):
    """Put original caption pixels back on top of the pasted head."""
    if text_mask is None or not text_mask.any():
        return out
    a = cv2.GaussianBlur((text_mask > 0).astype(np.float32), (0, 0), 0.8)[..., None]
    return (orig.astype(np.float32) * a + out.astype(np.float32) * (1 - a)).astype(np.uint8)
