"""Fixed outro signature: mascot slides in at bottom-right + '— the goat' (serif italic)."""
import math

import cv2
import numpy as np

from .config import ASSETS, OUT_FPS
from . import text as T
from .effects import ease_out_back, ease_out_cubic
from .videoio import read_rgba


class Signature:
    def __init__(self, W, H, n_frames, mascot=None, text="— the goat", dur=2.4,
                 font="playfair", width=0.30, margin_right=0.10, margin_bottom=0.15):
        self.W, self.H, self.n = W, H, n_frames
        self.f0 = max(0, n_frames - int(round(dur * OUT_FPS)))
        mp = mascot or (ASSETS / "mascot.png")
        self.mascot = None
        self.bust = False
        try:
            m = read_rgba(mp)
            # a figure cut off at the image bottom (bust / half body) is anchored to the frame bottom,
            # so the cut is hidden by the frame edge instead of floating in the air
            self.bust = (m[-3:, :, 3] > 128).mean() > 0.08
            aspect = m.shape[0] / m.shape[1]
            mw = int(min(W * width * (1.15 if self.bust else 1.0), H * (0.30 if self.bust else 0.24) / aspect))
            m = cv2.resize(m, (mw, int(round(mw * aspect))), interpolation=cv2.INTER_AREA)
            self.mascot = np.dstack([m[:, :, 2::-1], m[:, :, 3]])  # -> RGBA
        except Exception:  # noqa: BLE001
            print(f"  ! mascot not found ({mp}) - signature will be text only. Put your mascot at assets/mascot.png")
        self.tx, _ = T.render_block(text, font, int(W * 0.062), 500, italic=True, fill=(255, 255, 255),
                                    shadow=dict(offset=(0, 3), blur=5, alpha=0.75))
        self.mr, self.mb = int(W * margin_right), int(H * margin_bottom)
        if self.bust:
            self.mr, self.mb = int(W * 0.02), 0

    def avoid(self, boxes):
        """Move the signature up so it doesn't cover caption boxes (canvas coords x0,y0,x1,y1)."""
        mh = self.mascot.shape[0] if self.mascot is not None else self.tx.shape[0]
        left = self.W * 0.3
        for _ in range(4):
            bottom = self.H - self.mb
            top = bottom - mh
            hit = [b for b in boxes if b[2] > left and b[0] < self.W and b[3] > top and b[1] < bottom]
            if not hit:
                return
            new_bottom = min(b[1] for b in hit) - self.H * 0.015
            if new_bottom - mh < self.H * 0.35:   # no room above: go below the text instead
                below = max(b[3] for b in hit) + mh + self.H * 0.015
                if below < self.H - self.H * 0.03:
                    self.mb = int(self.H - below)
                return
            self.mb = int(self.H - new_bottom)
        self._fade_bottom()

    def _fade_bottom(self):
        """A bust lifted off the frame bottom gets a soft fade instead of a hard cut line."""
        if self.bust and self.mb > 0 and self.mascot is not None and not getattr(self, "_faded", False):
            h = self.mascot.shape[0]
            k = int(h * 0.22)
            ramp = np.ones(h, np.float32)
            ramp[h - k:] = np.linspace(1, 0, k) ** 1.6
            m = self.mascot.astype(np.float32)
            m[:, :, 3] *= ramp[:, None]
            self.mascot = m.astype(np.uint8)
            self._faded = True

    def draw(self, img, fi):
        if fi < self.f0:
            return img
        t = (fi - self.f0) / OUT_FPS
        H, W = img.shape[:2]
        # soft darkening in the corner so white text stays readable on any footage
        a = min(1.0, t / 0.35) * 0.45
        if a > 0:
            if not hasattr(self, "_shade"):
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                r = np.hypot((xx - W) / (W * 0.85), (yy - (H - self.mb)) / (H * 0.25))
                self._shade = np.clip(1 - r, 0, 1) ** 1.5
            img = (img.astype(np.float32) * (1 - a * self._shade[..., None])).astype(np.uint8)
        mx_final = W - self.mr
        bottom = H - self.mb
        if self.mascot is not None:
            mh, mw = self.mascot.shape[:2]
            p = ease_out_back(t / 0.55, 1.4)
            x_right = W + mw * 1.05 + (mx_final - W - mw * 1.05) * p
            bob = math.sin(max(0, t - 0.55) * 4.2) * H * 0.003 if t > 0.55 and not self.bust else 0
            rot = 0.0 if self.bust else 14 * (1 - ease_out_cubic(t / 0.6))
            spr = self.mascot
            if rot > 0.2:
                pad = int(mh * 0.15)
                spr = cv2.copyMakeBorder(spr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
                M = cv2.getRotationMatrix2D((spr.shape[1] / 2, spr.shape[0] - pad), -rot, 1)
                spr = cv2.warpAffine(spr, M, (spr.shape[1], spr.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
                off = pad
            else:
                off = 0
            T.composite_rgba(img, spr, x_right - mw - off, bottom - mh - off + bob)
            text_right = mx_final - mw - W * 0.015
            text_cy = bottom - mh * 0.30
            if self.bust:  # next to the chest, above TikTok's bottom caption area
                text_right = mx_final - mw - W * 0.012
                text_cy = min(bottom - mh * 0.55, H * 0.80)
        else:
            text_right = mx_final
            text_cy = bottom - self.tx.shape[0] / 2
        tt = t - 0.30
        if tt > 0:
            p = ease_out_cubic(tt / 0.45)
            th, tw = self.tx.shape[:2]
            x = text_right - tw + (1 - p) * W * 0.05
            T.composite_rgba(img, self.tx, x, text_cy - th / 2, opacity=p)
        return img
