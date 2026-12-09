"""Download fonts (Google Fonts, OFL) and AI models. Run: python meme.py setup"""
import sys
import requests
from .config import FONTS, MODELS, FONT_FILES, FONT_LICENSES, MODEL_FILES, MEDIA, OUT


def _get(url, dest, force=False):
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  ok   {dest.name}")
        return
    print(f"  get  {dest.name} ...", end="", flush=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    print(f" {dest.stat().st_size / 1e6:.1f} MB")


def run(force=False, rembg_models=True):
    for d in (FONTS, MODELS, MEDIA, OUT):
        d.mkdir(parents=True, exist_ok=True)
    print("Fonts (Google Fonts, SIL Open Font License):")
    for key, (url, name) in FONT_FILES.items():
        _get(url, FONTS / name, force)
    for fam, url in FONT_LICENSES.items():
        _get(url, FONTS / f"OFL-{fam}.txt", force)
    print("Models:")
    for name, url in MODEL_FILES.items():
        _get(url, MODELS / name, force)
    if rembg_models:
        print("rembg models (cached in ~/.rembg):")
        from rembg import new_session
        from .config import REMBG_MODEL, REMBG_FALLBACK
        for m in (REMBG_MODEL, REMBG_FALLBACK):
            try:
                new_session(m)
                print(f"  ok   {m}")
            except Exception as e:  # noqa: BLE001
                print(f"  FAIL {m}: {e}", file=sys.stderr)
    print("Done.")


def make_mascot(src, dest=None, model="birefnet-general"):
    """Cut the mascot out of its background (rembg) and save a trimmed transparent PNG."""
    import cv2
    import numpy as np
    from PIL import Image
    from rembg import new_session, remove
    from .config import ASSETS
    dest = dest or ASSETS / "mascot.png"
    img = Image.open(src).convert("RGBA")
    a0 = np.array(img)[:, :, 3]
    if a0.min() < 250:          # already transparent: keep as is
        rgba = np.array(img)
    else:
        mask = np.array(remove(img.convert("RGB"), session=new_session(model), only_mask=True))
        rgba = np.dstack([np.array(img)[:, :, :3], mask])
    ys, xs = np.nonzero(rgba[:, :, 3] > 8)
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    Image.fromarray(rgba).save(dest)
    print(f"mascot saved: {dest}  ({rgba.shape[1]}x{rgba.shape[0]})")
    return dest
