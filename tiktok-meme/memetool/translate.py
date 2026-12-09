"""Plan Hebrew replacement text for detected English captions: same place, size and style."""
import numpy as np

from . import text as T


def _body_ratio(family, weight):
    """Height of Hebrew letters (no ascender/descender) per 1px of font size."""
    f = T.font(family, 200, weight)
    rgba, _ = T.render_block("שבה", family, 200, weight, pad=0)
    ys = np.nonzero(rgba[:, :, 3].max(1) > 60)[0]
    return (ys.max() - ys.min() + 1) / 200 if len(ys) else 0.62


def plan_sprite(cap, heb, frame_w, frame_h, family=None, weight=None, color=None, stroke=None,
                size_mul=1.0, align=None):
    st = cap.style
    ref = cap.samples[max(cap.samples, key=lambda k: len(cap.samples[k]["text"]))]
    bx0, by0, bx1, by1 = ref["box"]
    nlines = len(ref["lines"])
    fam = family or st.get("family", "heebo")
    wt = weight or st.get("weight", 700)
    fill_bgr = color or st.get("fill_bgr", [255, 255, 255])
    fill = tuple(int(v) for v in fill_bgr[::-1])
    stroke_bgr = stroke if stroke is not None else st.get("stroke_bgr")
    strk = tuple(int(v) for v in stroke_bgr[::-1]) if stroke_bgr else None
    # size: Hebrew letter body ~= English cap height
    line_h = st.get("line_h", (by1 - by0) / max(1, nlines))
    ink = st.get("ink_h", line_h * 0.75)
    cap_h = ink if st.get("all_caps") else min(ink, line_h * 0.8)
    # Hebrew letters sit between x-height and cap height: match ~90% of the English cap height
    size = cap_h * 0.9 / _body_ratio(fam, wt) * size_mul
    bar = st.get("bar")
    # line spacing from the original
    if nlines > 1:
        cys = [(l["box"][1] + l["box"][3]) / 2 for l in ref["lines"]]
        pitch = float(np.median(np.diff(cys)))
        spacing = float(np.clip(pitch / size, 1.0, 1.6))
    else:
        spacing = 1.15
    margin_l, margin_r = bx0, frame_w - bx1
    al = align or st.get("align", "center")
    safe = frame_w * 0.045
    if al == "center":
        cx = frame_w / 2 if abs((bx0 + bx1) / 2 - frame_w / 2) < 0.08 * frame_w else (bx0 + bx1) / 2
        allowed = 2 * min(cx, frame_w - cx) - 2 * safe
        heb_align = "center"
    elif al == "left":  # mirror for RTL: right-aligned at the mirrored margin
        heb_align = "right"
        allowed = frame_w - max(margin_l, safe) - safe
    else:
        heb_align = "left"
        allowed = frame_w - max(margin_r, safe) - safe
    stroke_w = max(2, int(round(size * 0.075))) if strk else 0
    shadow = dict(offset=(0, max(1, size * 0.04)), blur=max(1, size * 0.06), alpha=0.6) if st.get("shadow") else None
    target_w = min(allowed, max(bx1 - bx0, allowed * 0.5) * 1.12)
    for _ in range(14):
        f = T.font(fam, size, wt)
        lines = T.balanced_wrap(heb, f, target_w)
        if len(lines) > nlines:
            lines = T.balanced_wrap(heb, f, allowed)
        fits_bar = True
        if bar:
            tot_h = size * spacing * (len(lines) - 1) + size * 1.25
            fits_bar = tot_h <= (bar[3] - bar[1]) * 0.86
        if (len(lines) <= max(nlines, 1) + (1 if nlines >= 2 else 0) and fits_bar) or size < cap_h * 0.75:
            break
        size *= 0.92
        stroke_w = max(2, int(round(size * 0.075))) if strk else 0
    rgba, meta = T.render_block("\n".join(lines), fam, size, wt, fill=fill, stroke=strk, stroke_width=stroke_w,
                                align=heb_align, line_spacing=spacing, shadow=shadow)
    ix0, iy0, ix1, iy1 = meta["ink"]
    ink_w, ink_hh = ix1 - ix0, iy1 - iy0
    cy = (by0 + by1) / 2
    if heb_align == "center":
        x = cx - (ix0 + ink_w / 2)
    elif heb_align == "right":
        x = (frame_w - max(margin_l, safe)) - ix1
    else:
        x = max(margin_r, safe) - ix0
    y = cy - (iy0 + ink_hh / 2)
    if bar:  # keep inside the solid caption bar
        m = (bar[3] - bar[1]) * 0.06
        y = float(np.clip(y, bar[1] + m - iy0, bar[3] - m - iy1))
    return {"rgba": rgba, "x": x, "y": y, "ref_box": ref["box"], "size": size, "lines": meta["lines"],
            "family": fam, "weight": wt}


def caption_mask(cap, f, shape):
    """Removal mask for caption `cap` at frame f: padded line boxes (uint8 255)."""
    H, W = shape[:2]
    m = np.zeros((H, W), np.uint8)
    blk = cap.block_at(f)
    for l in blk["lines"]:
        x0, y0, x1, y1 = l["box"]
        h = y1 - y0
        px, py = h * 0.30, h * 0.20
        m[int(max(0, y0 - py)):int(min(H, y1 + py + 1)), int(max(0, x0 - px)):int(min(W, x1 + px + 1))] = 255
    return m


def sprite_pos(cap, sp, f):
    blk = cap.block_at(f)
    r = sp["ref_box"]
    dx = (blk["box"][0] + blk["box"][2] - r[0] - r[2]) / 2
    dy = (blk["box"][1] + blk["box"][3] - r[1] - r[3]) / 2
    return sp["x"] + dx, sp["y"] + dy
