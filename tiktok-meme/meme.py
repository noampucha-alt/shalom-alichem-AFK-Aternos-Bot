#!/usr/bin/env python3
"""meme.py - Hebrew philosophy/politics meme editor for TikTok (1080x1920, H.264, 30fps).

  python meme.py setup                                    # fonts + AI models (once)
  python meme.py mascot icon.jpg                          # set the outro mascot (background removed)
  python meme.py fetch "Friedrich Nietzsche" --source wikimedia --type image
  python meme.py scan clip.mp4                            # list burned-in English captions
  python meme.py translate clip.mp4 "טקסט בעברית"          # replace English caption(s) with Hebrew
  python meme.py head clip.mp4 --face nietzsche.png       # meme cutout head on the person
  python meme.py edit clip.mp4 --style dramatic --music song.mp3
  python meme.py edit sisyphus.jpg --style page --caption "המעמד הביניים אחרי ש..."
  python meme.py qa out/clip_edit.mp4                     # re-run the automatic QA

Every render command accepts --preview (sample frames only, for approval before the full render)
and the options of the other stages, so one command can do everything, e.g.:
  python meme.py edit clip.mp4 --translate "אלוהים מת" --face nietzsche.png --style dramatic --music beat.mp3
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def common(p, default_style):
    g = p.add_argument_group("output")
    g.add_argument("-o", "--output", help="output .mp4 (default: out/<name>_<command>.mp4)")
    g.add_argument("--preview", action="store_true", help="render only sample frames for approval (no video)")
    g.add_argument("--fit", default="auto", choices=["auto", "crop", "blur", "black", "white"],
                   help="how to fit the source into 9:16 (auto: crop if close to 9:16 else blurred background)")
    g.add_argument("--focus", help="crop focus point X,Y (0-1) for --fit crop when there is no face, e.g. 0.4,0.5")
    g.add_argument("--start", type=float, help="trim: start time (s) in the source")
    g.add_argument("--dur", type=float, help="trim: duration (s)")
    g.add_argument("--image-dur", type=float, default=3.0, help="seconds per still image input")
    g.add_argument("--max-side", type=int, default=1920, help="cap source resolution for processing")
    g.add_argument("--crf", type=int, default=17, help="H.264 quality (lower = better, 17 ~ visually lossless)")
    g.add_argument("--preset", default="slow")
    g.add_argument("--no-qa", action="store_true", help="skip automatic QA after rendering")
    g.add_argument("--expect-english", action="store_true", help="QA: English text in the output is intended")
    g.add_argument("--mute", action="store_true", help="drop the clip's original audio")

    g = p.add_argument_group("signature outro")
    g.add_argument("--no-sign", action="store_true", help="no mascot outro (e.g. intermediate renders)")
    g.add_argument("--mascot", help="mascot image (default assets/mascot.png)")
    g.add_argument("--sign-text", default="— the goat")
    g.add_argument("--sign-dur", type=float, default=2.4)

    g = p.add_argument_group("translate (remove English, write Hebrew)")
    g.add_argument("--translate", action="append", metavar="HEBREW",
                   help="Hebrew text for a caption (repeat for several captions, in on-screen order)")
    g.add_argument("--keep-rest", action="store_true", help="translate only the first N captions, leave the rest")
    g.add_argument("--font", choices=["heebo", "rubik", "frank"], help="override detected font (frank = serif)")
    g.add_argument("--weight", type=int, help="override font weight 100-900")
    g.add_argument("--text-scale", type=float, default=1.0, help="multiply detected text size")
    g.add_argument("--text-color", help="override text color, hex e.g. ffffff")
    g.add_argument("--stroke-color", help="override outline color, hex")
    g.add_argument("--ocr-step", type=int, default=3, help="run OCR every N frames (boundaries are refined per frame)")

    g = p.add_argument_group("head (meme cutout)")
    g.add_argument("--face", help="face image to paste (photo or transparent PNG)")
    g.add_argument("--scale", type=float, default=1.12, help="head size relative to the original head")
    g.add_argument("--lift", type=float, default=0.0, help="move the pasted head up (+) / down (-), x face height")
    g.add_argument("--neck", type=float, default=0.12, help="how much neck to keep under the chin")
    g.add_argument("--mirror", action="store_true", help="mirror the face image")
    g.add_argument("--target", default="largest", choices=["largest", "left", "right"], help="which face to replace")
    g.add_argument("--outline", type=float, default=0.0, help="white sticker outline (e.g. 0.03)")
    g.add_argument("--shadow", type=float, default=0.45, help="drop shadow opacity under the head")

    g = p.add_argument_group("edit (TikTok effects)")
    g.add_argument("--style", default=default_style, choices=["edit", "page", "dramatic", "hype", "film", "clean"])
    g.add_argument("--grade", choices=["bw", "film", "pop", "none"], help="override the style's color grade")
    g.add_argument("--no-grain", action="store_true")
    g.add_argument("--music", help="audio file; zooms/shakes/flashes/cuts sync to its beats")
    g.add_argument("--music-offset", default="auto", help="seconds into the song to start ('auto' = on a downbeat)")
    g.add_argument("--music-vol", type=float, default=0.35, help="music volume under the original audio")
    g.add_argument("--music-mode", default="mix", choices=["mix", "replace"])
    g.add_argument("--hits", help="extra punch-zoom/shake times, e.g. 1.2,3.4")
    g.add_argument("--flash", help="extra white-flash times, e.g. 2.0")
    g.add_argument("--pop", action="append", metavar="T:TEXT",
                   help="bouncy pop-up text, e.g. '0.5:רגע...' or '1-3:טקסט' (repeatable)")
    g.add_argument("--caption", help="one static TikTok-style caption for the whole clip ('|' = line break)")
    g.add_argument("--caption-style", default="box", choices=["box", "dark", "outline"],
                   help="box: black on white (TikTok native), dark: white on black, outline: white + black stroke")
    g.add_argument("--caption-y", type=float, default=0.30, help="caption centre height, 0 (top) - 1 (bottom)")
    g.add_argument("--pop-pos", default="auto", choices=["auto", "top", "center", "lower", "bottom"],
                   help="auto = top, or lower when the face/head is high in the frame")
    g.add_argument("--pop-font", default="rubik", choices=["heebo", "rubik", "frank"])
    g.add_argument("--pop-anim", choices=["bounce", "snap"], help="text entrance (default from style)")
    g.add_argument("--pop-size", type=float, help="text size multiplier")
    g.add_argument("--pop-box", help="colored box behind pop text, hex e.g. ff2d55")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="meme.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="download fonts and models").add_argument("--force", action="store_true")

    mm = sub.add_parser("mascot", help="set your mascot: removes the background -> assets/mascot.png")
    mm.add_argument("image")

    f = sub.add_parser("fetch", help="download free/legal media (Pexels, Pixabay, Wikimedia, Internet Archive)")
    f.add_argument("query")
    f.add_argument("--source", default="wikimedia", choices=["wikimedia", "archive", "pexels", "pixabay"])
    f.add_argument("--type", default="image", choices=["image", "video"])
    f.add_argument("-n", type=int, default=3)
    f.add_argument("--start", type=float, help="archive: start time (s) of the part to cut")
    f.add_argument("--dur", type=float, help="archive: duration (s) of the part to cut")

    s = sub.add_parser("scan", help="list burned-in captions with timings")
    s.add_argument("inputs", nargs=1)
    s.add_argument("--all-text", action="store_true", help="any language, not only English")
    s.add_argument("--start", type=float)
    s.add_argument("--dur", type=float)
    s.add_argument("--ocr-step", type=int, default=3)
    s.add_argument("--max-side", type=int, default=1920)

    t = sub.add_parser("translate", help="replace burned-in English captions with Hebrew")
    t.add_argument("inputs", nargs=1)
    t.add_argument("hebrew", nargs="*", help="Hebrew text per caption (in on-screen order)")
    common(t, "clean")

    h = sub.add_parser("head", help="paste a meme cutout head that tracks the face")
    h.add_argument("inputs", nargs=1)
    common(h, "clean")

    e = sub.add_parser("edit", help="TikTok edit: zooms, shakes, flashes, bounce text, grade, beat sync")
    e.add_argument("inputs", nargs="+", help="one or more clips/images (cut together on the beat)")
    common(e, "dramatic")

    q = sub.add_parser("qa", help="check a finished video")
    q.add_argument("video")
    q.add_argument("--expect-english", action="store_true")

    o = ap.parse_args(argv)
    if o.cmd == "setup":
        from memetool import setup_assets
        setup_assets.run(force=o.force)
        return
    if o.cmd == "mascot":
        from memetool import setup_assets
        setup_assets.make_mascot(o.image)
        return
    if o.cmd == "fetch":
        from memetool import fetch
        fetch.run(o.query, o.source, o.type, o.n, o.start, o.dur)
        return
    if o.cmd == "qa":
        from memetool import qa
        rep = qa.run(o.video, expect_english=o.expect_english)
        sys.exit(0 if rep["ok"] else 1)
    if o.cmd == "scan":
        from memetool import pipeline
        pipeline.scan(o.inputs[0], o)
        return
    if o.cmd == "translate":
        o.translate = (o.translate or []) + o.hebrew
        if not o.translate:
            ap.error('translate needs the Hebrew text, e.g. python meme.py translate clip.mp4 "טקסט"')
    if o.cmd == "head" and not o.face:
        ap.error("head needs --face image.png")
    from memetool import pipeline
    res = pipeline.render(o)
    if res.get("qa") and not res["qa"]["ok"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
