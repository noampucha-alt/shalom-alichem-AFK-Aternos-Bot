"""Automatic post-render QA: leftover English text, single-frame glitches (flicker),
original-head peeking, export format. Also writes a contact sheet for a human look."""
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import OUT_W, OUT_H, OUT_FPS
from . import captions
from .videoio import frames, probe


def contact_sheet(path, dest, n=12, cols=6, width=270):
    info = probe(path)
    idx = set(np.linspace(0, info.nframes - 1, n).astype(int).tolist())
    tiles = []
    for i, f in enumerate(frames(path)):
        if i in idx:
            h = int(f.shape[0] * width / f.shape[1])
            t = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{i / OUT_FPS:5.2f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, f"{i / OUT_FPS:5.2f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)]
    sheet = np.vstack(rows)
    cv2.imwrite(str(dest), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return dest


def _words(t):
    return {w for w in re.findall(r"[a-z]{3,}", t.lower())}


def _matches_removed(text, removed_words):
    import difflib
    return any(difflib.SequenceMatcher(None, w, r).ratio() >= 0.8 for w in _words(text) for r in removed_words)


def check(path, intentional=(), sign_start=None, peek=None, ocr_every=0.2, expect_english=False, removed=None):
    """removed: English caption texts that the render was supposed to remove. Text matching them is a
    PROBLEM; other English (signs, logos, shirts in the footage) is only reported as info."""
    """intentional: times (s) of deliberate flashes/cuts/punches (not glitches)."""
    path = str(path)
    rep = {"file": path, "problems": [], "warnings": []}
    # 1. format
    d = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
                                  capture_output=True, text=True, check=True).stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    fr = v["r_frame_rate"].split("/")
    fmt = {"codec": v["codec_name"], "w": v["width"], "h": v["height"], "fps": round(int(fr[0]) / int(fr[1]), 3),
           "pix_fmt": v["pix_fmt"], "audio": any(s["codec_type"] == "audio" for s in d["streams"])}
    rep["format"] = fmt
    if (fmt["codec"], fmt["w"], fmt["h"], fmt["fps"], fmt["pix_fmt"]) != ("h264", OUT_W, OUT_H, OUT_FPS, "yuv420p"):
        rep["problems"].append(f"format is {fmt}, expected h264 {OUT_W}x{OUT_H} {OUT_FPS}fps yuv420p")
    # 2. scan frames
    step = max(1, int(round(ocr_every * OUT_FPS)))
    small, leftovers = [], []
    for i, f in enumerate(frames(path)):
        small.append(cv2.cvtColor(cv2.resize(f, (135, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32))
        if not expect_english and i % step == 0:
            for det in captions.detect(f, min_score=0.6, english_only=True):
                t = det["text"].lower()
                if "goat" in t or "the go" in t:
                    continue
                if not re.search(r"[a-z]{3,}", t):  # OCR misreads of Hebrew look like 'X 3- 7U'
                    continue
                if sign_start is not None and i / OUT_FPS >= sign_start - 0.05 and det["box"][1] > OUT_H * 0.6:
                    continue
                leftovers.append({"t": round(i / OUT_FPS, 2), "text": det["text"], "box": [int(x) for x in det["box"]]})
    rw = set().union(*[_words(r) for r in removed]) if removed else set()
    bad = [x for x in leftovers if rw and _matches_removed(x["text"], rw)]
    info = [x for x in leftovers if x not in bad]
    if bad:
        rep["problems"].append(f"removed English caption still visible in {len(bad)} sampled frames")
    if info:
        rep["warnings"].append(f"other English text in the footage (not a removed caption) in {len(info)} sampled frames")
    rep["leftover_text"] = bad[:30]
    rep["other_text"] = info[:30]
    # 3. single-frame glitches (a frame that differs from both neighbours, while they agree)
    glitches = []
    near = lambda t: any(abs(t - x) < 0.5 for x in intentional)  # noqa: E731
    for i in range(1, len(small) - 1):
        d01 = np.abs(small[i] - small[i - 1]).mean()
        d12 = np.abs(small[i + 1] - small[i]).mean()
        d02 = np.abs(small[i + 1] - small[i - 1]).mean()
        if d01 > 6 and d12 > 6 and d02 < 0.4 * min(d01, d12) and not near(i / OUT_FPS):
            glitches.append(round(i / OUT_FPS, 2))
    if glitches:
        rep["problems"].append(f"{len(glitches)} single-frame flicker/glitch frames")
    rep["glitches"] = glitches[:50]
    # 4. head peeking (from the render's own measurement)
    if peek is not None:
        pk = np.array(peek)
        bad = np.nonzero(pk > 0.01)[0]
        rep["peek_max"] = round(float(pk.max()) if len(pk) else 0, 4)
        if len(bad):
            rep["problems"].append(f"original head visible (>1% of head area) in {len(bad)} frames, "
                                   f"e.g. t={[round(b / OUT_FPS, 2) for b in bad[:5]]} -> try --scale 1.25")
    rep["ok"] = not rep["problems"]
    return rep


def run(path, report_dir=None, **kw):
    rep = check(path, **kw)
    stem = Path(path).with_suffix("")
    sheet = contact_sheet(path, f"{stem}_qa.jpg")
    rep["contact_sheet"] = str(sheet)
    Path(f"{stem}_qa.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), "utf-8")
    print(f"QA {'PASSED' if rep['ok'] else 'FOUND PROBLEMS'}  ({rep['format']['w']}x{rep['format']['h']} "
          f"{rep['format']['codec']} {rep['format']['fps']}fps)")
    for p in rep["problems"]:
        print("  ✗", p)
    for p in rep["leftover_text"][:5]:
        print(f"     {p['t']}s: '{p['text']}' at {p['box']}")
    for w in rep["warnings"]:
        print("  ·", w, "-", ", ".join(sorted({x['text'] for x in rep.get('other_text', [])}))[:120])
    if rep["glitches"]:
        print("     glitch at:", rep["glitches"][:10])
    print("  contact sheet:", sheet)
    return rep
