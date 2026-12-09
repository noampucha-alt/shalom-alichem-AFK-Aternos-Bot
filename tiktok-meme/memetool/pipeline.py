"""The render engine. Stages (each optional):

  source resolution:  remove English captions (inpaint) -> paste head -> Hebrew captions
                      (or restore original captions over the head)
  1080x1920 canvas:   conform 9:16 -> camera (push-in, punch zoom, shake) -> pop-up text
                      -> grade / vignette / grain -> white flashes -> signature outro
  export:             H.264 yuv420p 30fps + mixed audio (original + music) -> automatic QA
"""
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .config import OUT, OUT_W, OUT_H, OUT_FPS
from . import captions as C
from . import effects as E
from . import head as HD
from . import text as T
from . import translate as TR
from . import videoio as V


def log(msg):
    print(msg, flush=True)


class Progress:
    def __init__(self, label):
        self.label, self.t0, self.last = label, time.time(), 0

    def __call__(self, i, n):
        if time.time() - self.last > 2 or i == n - 1:
            self.last = time.time()
            print(f"\r  {self.label}: {100 * (i + 1) / max(n, 1):5.1f}%  ({time.time() - self.t0:5.1f}s)", end="", flush=True)

    def done(self):
        print(f"\r  {self.label}: done in {time.time() - self.t0:.1f}s          ", flush=True)


def parse_times(s):
    if not s:
        return []
    return [float(x) for x in str(s).replace(" ", "").split(",") if x]


def parse_pops(pops):
    """'1.2:טקסט' or '1.2-3.0:טקסט' -> (t0, t1, text)."""
    out = []
    for p in pops or []:
        tm, _, txt = p.partition(":")
        if "-" in tm:
            a, b = tm.split("-")
            out.append((float(a), float(b), txt))
        else:
            out.append((float(tm), None, txt))
    return out


# --------------------------------------------------------------------------- main
def render(o):
    t_start = time.time()
    # an input may carry its own trim / speed: clip.mp4@12.5+0.8 (start 12.5s, 0.8s long), ...*0.5 = half speed
    specs = []
    for p in o.inputs:
        m = re.match(r"^(.*?)(?:@([\d.]+)\+([\d.]+))?(?:\*([\d.]+))?$", str(p))
        specs.append((m.group(1), float(m.group(2)) if m.group(2) else None,
                      float(m.group(3)) if m.group(3) else None, float(m.group(4)) if m.group(4) else 1.0))
    inputs = [sp[0] for sp in specs]
    stem = Path(inputs[0]).stem
    out_path = Path(o.output) if o.output else OUT / f"{stem}_{o.cmd}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st = dict(E.STYLES[o.style])
    if o.no_grain:
        st["grain"] = 0
    if o.grade:
        st["grade"] = o.grade

    # ---------------------------------------------------------------- music / beats
    beats = None
    if o.music:
        from . import beat
        log(f"• analysing music beats: {o.music}")
        if o.music_offset == "auto":
            est = sum(V.probe(p, o.image_dur).duration for p in inputs)
            o.music_offset = beat.best_offset(o.music, est)
        o.music_offset = float(o.music_offset or 0)
        beats = beat.analyze(o.music, o.music_offset, 300)
        log(f"  tempo {beats['tempo']:.0f} BPM, {len(beats['beats'])} beats, music starts at {o.music_offset:.2f}s")

    # ---------------------------------------------------------------- load sources
    segs = []
    for k, (p, s_start, s_dur, speed) in enumerate(specs):
        info = V.probe(p, o.image_dur)
        start = s_start if s_start is not None else o.start
        dur = (s_dur * speed if s_dur else o.dur) if not info.is_image else None
        fr = V.read_all(p, start=start if not info.is_image else None, dur=dur,
                        image_duration=s_dur or o.image_dur, max_side=o.max_side)
        if speed != 1.0 and len(fr) > 1:  # retime (slow-mo blends neighbouring frames, no stutter)
            m_out = max(1, int(round(len(fr) / speed)))
            src = np.linspace(0, len(fr) - 1, m_out)
            fr = [fr[int(x)] if x == int(x) or int(x) + 1 >= len(fr) else
                  cv2.addWeighted(fr[int(x)], 1 - (x - int(x)), fr[int(x) + 1], x - int(x), 0) for x in src]
        if beats and len(inputs) > 1 and beats["beats"]:  # cut every clip on the beat grid
            period = 60 / beats["tempo"]
            nb = max(2, int(len(fr) / OUT_FPS / period))
            fr = fr[:max(1, int(round(nb * period * OUT_FPS)))] if not info.is_image else \
                [fr[0]] * int(round(max(2, round(o.image_dur / period)) * period * OUT_FPS))
        segs.append({"path": p, "info": info, "frames": fr, "start": start, "speed": speed})
        log(f"• loaded {Path(p).name}: {fr[0].shape[1]}x{fr[0].shape[0]}, {len(fr)} frames ({len(fr) / OUT_FPS:.2f}s)")

    # ---------------------------------------------------------------- analysis per segment
    texts = list(o.translate or [])
    face_cutout = None
    if o.face:
        log(f"• preparing head cutout from {o.face} (rembg + landmarks)")
        face_cutout = HD.prepare_cutout(o.face, neck=o.neck)
    for s in segs:
        fr = s["frames"]
        s["caps"], s["sprites"], s["restore_caps"], s["head"] = [], {}, [], None
        s["cuts"] = [] if s["info"].is_image else HD.scene_cuts(fr)
        if texts or o.cmd == "translate":
            pr = Progress("detecting English captions (OCR)")
            caps = C.track(fr, step=o.ocr_step, progress=pr)
            pr.done()
            for c in caps:
                k0 = max(c.samples, key=lambda k: len(c.samples[k]["text"]))
                c.style = C.estimate_style(fr[k0], c.samples[k0], fr[0].shape[1])
                log(f"  [{c.id}] {c.start / OUT_FPS:5.2f}-{(c.end + 1) / OUT_FPS:5.2f}s  \"{c.text}\"  "
                    f"({c.style['family']} {c.style['weight']}, {'outline' if c.style['stroke_bgr'] else 'no outline'}, "
                    f"{'flat bg' if c.style['flat_bg'] else 'over video'}, {c.style['align']})")
            if not caps:
                log("  ! no English captions found")
            take = caps if not o.keep_rest else caps[:len(texts)]
            if len(texts) < len(take):
                if len(texts) == 1 and len({c.text for c in take}) == 1:
                    texts = texts * len(take)
                else:
                    raise SystemExit(f"\nFound {len(take)} captions but got {len(texts)} Hebrew texts. Pass one text per "
                                     "caption in the order listed above (use | for a manual line break), "
                                     "or --keep-rest to translate only the first ones.")
            for c in take:
                heb = texts.pop(0)
                s["sprites"][c.id] = TR.plan_sprite(c, heb, fr[0].shape[1], fr[0].shape[0], family=o.font,
                                                 weight=o.weight, size_mul=o.text_scale,
                                                 color=_hex_bgr(o.text_color), stroke=_hex_bgr(o.stroke_color))
                log(f"     -> \"{heb}\"  ({s['sprites'][c.id]['family']} {s['sprites'][c.id]['weight']}, "
                    f"{s['sprites'][c.id]['size']:.0f}px, {len(s['sprites'][c.id]['lines'])} line(s))")
            s["caps"] = take
        if face_cutout is not None and not s["info"].is_image:
            pr = Progress("tracking face + anti-peek analysis")
            s["head"] = HD.plan(fr, face_cutout, scale=o.scale, lift=o.lift, pick=o.target,
                                mirror=o.mirror, progress=pr)
            pr.done()
            trk = s["head"]["track"]
            vis = sum(t is not None for t in trk)
            if vis == 0:
                raise SystemExit("\n✗ No face found in the clip, so there's nothing to paste the head on. "
                                 "Try --start/--dur on a part where the face is visible, or a clip with a clearer face.")
            if vis < 0.6 * len(fr):
                log(f"  ! face found only in {vis}/{len(fr)} frames - the head is hidden where the face is lost")
            log(f"  face visible in {vis}/{len(fr)} frames; peek max {max(s['head']['peek'] or [0]):.3f}, "
                f"scale x{min(s['head']['scale_mul']):.2f}-{max(s['head']['scale_mul']):.2f}")
            fh = [t["fh"] for t in trk if t]
            if fh:
                up = np.median(fh) * o.scale / face_cutout["params"]["fh"]
                if up > 1.6:
                    log(f"  ! the face image is upscaled x{up:.1f} - use a higher-resolution photo for a crisper head")
            if not s["caps"]:  # keep ORIGINAL captions above the head
                pr = Progress("detecting captions to keep above the head")
                s["restore_caps"] = C.track(fr, step=o.ocr_step, english_only=False, progress=pr)
                pr.done()

    # ---------------------------------------------------------------- timeline + events
    seg_start, n = [], 0
    for s in segs:
        seg_start.append(n)
        n += len(s["frames"])
    if n / OUT_FPS < o.sign_dur + 0.5 and not o.no_sign:
        log("  (clip shorter than the outro - outro will overlap the whole clip)")
    cuts_t = [b / OUT_FPS for b in seg_start[1:]]
    scene_t = [(seg_start[k] + c) / OUT_FPS for k, s in enumerate(segs) for c in s["cuts"]]
    cap_t = [(seg_start[k] + c.start) / OUT_FPS for k, s in enumerate(segs) for c in s["caps"] if c.start > 0]
    hits = parse_times(o.hits)
    flashes = parse_times(o.flash)
    if beats:
        src = beats["beats"] if o.style == "hype" else beats["downbeats"] if o.style == "dramatic" else []
        hits += [b for b in src if b < n / OUT_FPS - 0.2]
        if o.style == "hype":
            flashes += [b for b in beats["downbeats"] if 0.2 < b < n / OUT_FPS]
    elif not hits and st["auto_hits"]:
        hits = sorted(set(cap_t + cuts_t + scene_t)) or list(np.arange(0.6, n / OUT_FPS - 1, st["auto_hits"]))
    if st["flash"] > 0:
        flashes += cuts_t + scene_t
    hits, flashes = sorted(set(round(h, 3) for h in hits)), sorted(set(round(f, 3) for f in flashes if f > 0.05))
    # focus point for crop / zoom: median face position (stable, no wobble)
    focus = (0.5, 0.45)
    if getattr(o, "focus", None):
        ux, uy = (float(v) for v in o.focus.split(","))
        for s in segs:
            s["focus"] = (ux, uy)  # face tracking below overrides this where a head is pasted
    for s in segs:
        if s["head"]:
            pts = [(t["cx"], t["cy"]) for t in s["head"]["track"] if t]
            if pts:
                h, w = s["frames"][0].shape[:2]
                fx, fy = np.median(np.array(pts), 0)
                s["focus"] = (float(fx / w), float(fy / h))
                # zoom/punch pivots on the head (slightly above the face center) -> never crops it away
                fhm = float(np.median([t["fh"] for t in s["head"]["track"] if t]))
                cx, cy = E.conform_point(fx, fy - 0.25 * fhm, w, h, o.fit, s["focus"] if o.fit in ("crop", "auto") else None)
                s["zoom_focus"] = (float(np.clip(cx / OUT_W, 0.2, 0.8)), float(np.clip(cy / OUT_H, 0.2, 0.8)))

    pops = []
    plist = sorted(parse_pops(o.pop))
    pop_pos = o.pop_pos
    if pop_pos == "auto":  # put pop text where the (pasted) head isn't
        pop_pos = "top"
        for s in segs:
            if s.get("zoom_focus") and s["zoom_focus"][1] < 0.42:
                pop_pos = "lower"
    for k, (t0, t1, txt) in enumerate(plist):
        # the outro sits in the bottom-right corner, so top/center pops (the punchline) may run over it;
        # only pops at the bottom would collide with it
        end_clip = n / OUT_FPS - (o.sign_dur if not o.no_sign and pop_pos in ("bottom", "lower") else 0.05)
        nxt = plist[k + 1][0] - 0.05 if k + 1 < len(plist) else end_clip
        t1 = min(t1, nxt) if t1 is not None else min(nxt, t0 + 2.5 if k + 1 == len(plist) else nxt)
        pops.append(E.PopText(txt, t0, max(t1, t0 + 0.4), pos=pop_pos, family=o.pop_font, highlight=_hex_rgb(o.pop_box),
                              anim=o.pop_anim or st.get("pop_anim", "bounce"), size=int(92 * (o.pop_size or 1.0))))

    if getattr(o, "caption", None):
        cap = E.NativeCaption(o.caption.replace("|", "\n"), style=o.caption_style, y=o.caption_y)
        pops.insert(0, cap)

    sig = None
    if not o.no_sign:
        from .signature import Signature
        sig = Signature(OUT_W, OUT_H, n, mascot=o.mascot, text=o.sign_text, dur=o.sign_dur)
        boxes = []  # captions visible during the outro, in canvas coordinates
        for k, s in enumerate(segs):
            h0, w0 = s["frames"][0].shape[:2]
            foc = s.get("focus") if o.fit in ("crop", "auto") else None
            for c in s["caps"] + s["restore_caps"]:
                if seg_start[k] + c.end < sig.f0:
                    continue
                if c.id in s["sprites"] and c in s["caps"]:
                    sp = s["sprites"][c.id]
                    bx = (sp["x"], sp["y"], sp["x"] + sp["rgba"].shape[1], sp["y"] + sp["rgba"].shape[0])
                else:
                    bx = c.block_at(c.end)["box"]
                p0 = E.conform_point(bx[0], bx[1], w0, h0, o.fit, foc)
                p1 = E.conform_point(bx[2], bx[3], w0, h0, o.fit, foc)
                boxes.append((p0[0], p0[1], p1[0], p1[1]))
        sig.avoid(boxes)

    # ---------------------------------------------------------------- frames to produce
    if o.preview:
        sel = sorted(set([int(n * f) for f in (0.08, 0.3, 0.55, 0.8)] +
                         [min(n - 1, int(h * OUT_FPS) + 3) for h in hits[:2]] +
                         ([n - 1] if sig else [])))
        sel = [i for i in sel if 0 <= i < n]
    else:
        sel = None
    writer = None if o.preview else V.Writer(out_path, OUT_W, OUT_H, crf=o.crf, preset=o.preset)

    from .inpaint import TemporalInpainter
    inp = TemporalInpainter()
    pasters = {}
    previews = []
    pr = Progress("rendering" if not o.preview else "rendering preview frames")
    peek_all = []
    for k, s in enumerate(segs):
        fr = s["frames"]
        H0, W0 = fr[0].shape[:2]
        if s["head"] is not None:
            pasters[k] = HD.HeadPaster(face_cutout, o.scale, o.lift, shadow=o.shadow, outline=o.outline, mirror=o.mirror)
            peek_all += s["head"]["peek"]
        for j, orig in enumerate(fr):
            gi = seg_start[k] + j
            if sel is not None and gi not in sel:
                continue
            cur = orig
            active = [c for c in s["caps"] if c.start <= j <= c.end]
            for c in active:                                   # 1. remove English
                cur = inp(cur, TR.caption_mask(c, j, cur.shape), key=(k, c.id))
            if s["head"] is not None and s["head"]["track"][j] is not None:   # 2. head
                cur, _ = pasters[k].composite(cur, s["head"]["track"][j], s["head"]["scale_mul"][j])
            if active:                                         # 3a. Hebrew on top
                cur = cur.copy()
                for c in active:
                    sp = s["sprites"][c.id]
                    x, y = TR.sprite_pos(c, sp, j)
                    T.composite_rgba(cur, sp["rgba"], x, y)
            elif s["restore_caps"] and s["head"] is not None:  # 3b. original captions stay above the head
                m = np.zeros(orig.shape[:2], np.uint8)
                for c in s["restore_caps"]:
                    if c.start <= j <= c.end:
                        for l in c.block_at(j)["lines"]:
                            gm, _ = C.glyph_mask(orig, l["box"])
                            hh = l["box"][3] - l["box"][1]
                            r = max(1, int(hh * 0.06))
                            m |= cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                cur = HD.restore_text(cur, orig, m)
            # ---- canvas
            canvas = E.conform(cur, o.fit, focus=s.get("focus") if o.fit in ("crop", "auto") else None)
            zoom, dx, dy, rot, foc = E.camera(gi, n, st, hits, s.get("zoom_focus", focus),
                                              shot=(gi - seg_start[k], len(s["frames"])))
            canvas = E.apply_camera(canvas, zoom, dx, dy, rot, foc)
            if st.get("whip"):  # zoom-blur across the cut: 2 frames before, 3 after
                near = [gi - c * OUT_FPS for c in cuts_t + scene_t if -2 <= gi - c * OUT_FPS < 3]
                if near:
                    d = min(near, key=abs)
                    canvas = E.zoom_blur(canvas, st["whip"] * (1 - abs(d + 0.5) / 3.5))
            if st["rgb"]:
                env = max([np.exp(-(gi / OUT_FPS - h) / 0.12) for h in hits if 0 <= gi / OUT_FPS - h < 0.6] or [0])
                canvas = E.rgb_split(canvas, st["rgb"] * env)
            canvas = E.finish(canvas, gi, st, seed=7)
            for p in pops:
                canvas = p.draw(canvas, gi)
            fa = E.flash_alpha(gi, flashes, st["flash"] or 0.8)
            if fa > 0.003:
                canvas = (canvas.astype(np.float32) * (1 - fa) + 255 * fa).astype(np.uint8)
            if sig:
                canvas = sig.draw(canvas, gi)
            if writer:
                writer.write(canvas)
            else:
                previews.append((gi, canvas))
            pr(gi, n)
    pr.done()

    meta = {"hits": hits, "flashes": flashes, "cuts": cuts_t + scene_t, "n": n,
            "sign_start": (n - int(o.sign_dur * OUT_FPS)) / OUT_FPS if sig else None}
    if o.preview:
        pdir = OUT / "preview" / stem
        pdir.mkdir(parents=True, exist_ok=True)
        tiles = []
        for gi, c in previews:
            cv2.imwrite(str(pdir / f"frame_{gi:05d}.png"), c)
            t = cv2.resize(c, (360, 640), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{gi / OUT_FPS:.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(t, f"{gi / OUT_FPS:.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(t)
        sheet = np.hstack(tiles)
        sp = OUT / "preview" / f"{stem}_{o.cmd}_preview.jpg"
        cv2.imwrite(str(sp), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        log(f"\nPREVIEW: {sp}\n  full-size frames: {pdir}/\n  approve? then run the same command without --preview")
        return {"preview": str(sp)}

    # ---------------------------------------------------------------- audio
    sr = 48000
    total = int(round(n / OUT_FPS * sr))
    parts = []
    for s in segs:
        ns = int(round(len(s["frames"]) / OUT_FPS * sr))
        info = s["info"]
        parts.append(V.read_audio(None if info.is_image or o.mute or s["speed"] != 1.0 else s["path"], ns,
                                  start=s["start"], dur=len(s["frames"]) / OUT_FPS, sr=sr))
    audio = np.concatenate(parts)[:total] if parts else np.zeros((total, 2), np.float32)
    if len(audio) < total:
        audio = np.vstack([audio, np.zeros((total - len(audio), 2), np.float32)])
    has_orig = np.abs(audio).max() > 1e-4
    if o.music:
        mus = V.read_audio(o.music, total, start=o.music_offset, sr=sr)
        g = 1.0 if (o.music_mode == "replace" or not has_orig) else o.music_vol
        if o.music_mode == "replace":
            audio[:] = 0
        fi_n, fo_n = int(0.03 * sr), int(min(1.0, n / OUT_FPS / 4) * sr)
        env = np.ones(total, np.float32)
        env[:fi_n] = np.linspace(0, 1, fi_n)
        env[-fo_n:] = np.linspace(1, 0, fo_n) ** 1.5
        audio = audio + mus * g * env[:, None]
    peak = np.abs(audio).max()
    if peak > 0.98:  # soft limiter
        audio = np.tanh(audio / peak * 1.2) / np.tanh(1.2) * 0.97
    wav = out_path.with_suffix(".mix.wav")
    V.write_wav(wav, audio, sr)
    writer.close(audio=wav)
    wav.unlink(missing_ok=True)
    log(f"\n✔ rendered {out_path}  ({n / OUT_FPS:.2f}s, {time.time() - t_start:.0f}s)")
    rep = None
    if not o.no_qa:
        from . import qa
        log("• automatic QA (leftover English, flicker, head peeking, format)...")
        rep = qa.run(out_path, intentional=hits + flashes + cuts_t + scene_t + [p.t0 for p in pops] + [p.t1 for p in pops if p.t1 < 1e8],
                     sign_start=meta["sign_start"], peek=peek_all or None, expect_english=bool(o.expect_english),
                     removed=[c.text for s in segs for c in s["caps"]])
    Path(str(out_path.with_suffix("")) + "_render.json").write_text(json.dumps(
        {"inputs": inputs, "style": o.style, **meta, "inpaint": inp.stats}, ensure_ascii=False, indent=2), "utf-8")
    return {"output": str(out_path), "qa": rep}


def _hex_bgr(h):
    if not h:
        return None
    h = h.lstrip("#")
    return [int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]


def _hex_rgb(h):
    if not h:
        return None
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def scan(path, o):
    fr = V.read_all(path, start=o.start, dur=o.dur, max_side=o.max_side)
    pr = Progress("OCR")
    caps = C.track(fr, step=o.ocr_step, english_only=not o.all_text, progress=pr)
    pr.done()
    out = []
    for c in caps:
        k0 = max(c.samples, key=lambda k: len(c.samples[k]["text"]))
        c.style = C.estimate_style(fr[k0], c.samples[k0], fr[0].shape[1])
        out.append(c.to_json(OUT_FPS))
        print(f"[{c.id}] {c.start / OUT_FPS:5.2f}-{(c.end + 1) / OUT_FPS:5.2f}s  \"{c.text}\"")
    return out
