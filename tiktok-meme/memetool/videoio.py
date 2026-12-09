"""Video/image IO through ffmpeg pipes (fast, exact control over encoding)."""
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import OUT_FPS

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Info:
    path: str
    w: int
    h: int
    fps: float
    duration: float
    nframes: int          # at OUT_FPS
    has_audio: bool
    is_image: bool = False


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXT


def probe(path, image_duration=3.0) -> Info:
    if is_image(path):
        img = read_image(path)
        h, w = img.shape[:2]
        return Info(str(path), w, h, OUT_FPS, image_duration, int(round(image_duration * OUT_FPS)), False, True)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    vs = next(s for s in d["streams"] if s["codec_type"] == "video")
    w, h = int(vs["width"]), int(vs["height"])
    rot = 0
    for sd in vs.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    rot = int(vs.get("tags", {}).get("rotate", rot))
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = (vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    dur = float(d["format"].get("duration") or vs.get("duration") or 0)
    has_audio = any(s["codec_type"] == "audio" for s in d["streams"])
    return Info(str(path), w, h, fps, dur, max(1, int(round(dur * OUT_FPS))), has_audio)


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * a + 0 * (1 - a)).astype(np.uint8)
    if img.dtype != np.uint8:
        img = (img / 256).astype(np.uint8)
    return img


def read_rgba(path):
    """Read an image keeping alpha (BGRA uint8)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def fit_size(w, h, max_side):
    if not max_side or max(w, h) <= max_side:
        return w, h
    s = max_side / max(w, h)
    return int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2


def frames(path, fps=OUT_FPS, start=None, dur=None, image_duration=3.0, max_side=None):
    """Yield BGR uint8 frames resampled to a constant `fps` (and capped to `max_side`)."""
    info = probe(path, image_duration)
    if info.is_image:
        img = read_image(path)
        w, h = fit_size(img.shape[1], img.shape[0], max_side)
        if (w, h) != (img.shape[1], img.shape[0]):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        for _ in range(info.nframes):
            yield img.copy()
        return
    W, H = fit_size(info.w, info.h, max_side)
    cmd = ["ffmpeg", "-loglevel", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path)]
    if dur:
        cmd += ["-t", str(dur)]
    vf = f"fps={fps}" + (f",scale={W}:{H}:flags=lanczos" if (W, H) != (info.w, info.h) else "")
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = W * H * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
    finally:
        p.stdout.close()
        p.wait()


def read_all(path, **kw):
    return list(frames(path, **kw))


class Writer:
    """H.264 / yuv420p / 30fps MP4 writer (TikTok-ready)."""

    def __init__(self, path, w, h, fps=OUT_FPS, crf=17, preset="slow"):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path + ".video.mp4"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high",
               "-level", "4.2", "-pix_fmt", "yuv420p", "-g", str(fps * 2), "-bf", "2",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
               "-movflags", "+faststart", self.tmp]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10 ** 8)
        self.w, self.h, self.n = w, h, 0

    def write(self, frame):
        assert frame.shape[:2] == (self.h, self.w), (frame.shape, self.w, self.h)
        self.p.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self, audio=None):
        """audio: path to an audio file (wav/m4a/mp3) to mux, or None for silent."""
        self.p.stdin.close()
        self.p.wait()
        dur = self.n / OUT_FPS
        if audio:
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", self.tmp, "-i", str(audio),
                   "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                   "-ar", "48000", "-t", f"{dur:.3f}", "-movflags", "+faststart", self.path]
        else:  # TikTok prefers a (silent) audio track to exist
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", self.tmp, "-f", "lavfi",
                   "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-t", f"{dur:.3f}",
                   "-movflags", "+faststart", self.path]
        subprocess.run(cmd, check=True)
        Path(self.tmp).unlink(missing_ok=True)
        return self.path


def extract_audio(path, dest, start=None, dur=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path)]
    if dur:
        cmd += ["-t", str(dur)]
    cmd += ["-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest)]
    subprocess.run(cmd, check=True)
    return dest


def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return bool(out.strip())


def read_audio(path, n_samples, start=None, dur=None, sr=48000):
    """Decode audio to float32 stereo (n, 2), padded/truncated to n_samples. Silence if none."""
    out = np.zeros((n_samples, 2), np.float32)
    if path is None or is_image(path) or not has_audio(path):
        return out
    cmd = ["ffmpeg", "-loglevel", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path)]
    if dur:
        cmd += ["-t", str(dur)]
    cmd += ["-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    a = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)
    k = min(len(a), n_samples)
    out[:k] = a[:k]
    return out


def write_wav(path, audio, sr=48000):
    import soundfile as sf
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return path
