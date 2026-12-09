"""Beat detection for music sync (librosa)."""
import numpy as np


def analyze(path, offset=0.0, duration=None):
    """Return dict(tempo, beats[s], strong[s], downbeats[s]) relative to `offset`."""
    import librosa
    y, sr = librosa.load(str(path), sr=22050, mono=True, offset=offset, duration=duration)
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(frames, sr=sr)
    if len(beats) == 0:
        return {"tempo": tempo, "beats": [], "strong": [], "downbeats": []}
    strength = onset[np.clip(frames, 0, len(onset) - 1)]
    # downbeats: the phase (0..3) whose beats carry the most energy
    phase = int(np.argmax([strength[k::4].sum() for k in range(4)]))
    down = beats[phase::4]
    strong = beats[strength >= np.percentile(strength, 70)]
    return {"tempo": tempo, "beats": beats.tolist(), "strong": strong.tolist(), "downbeats": down.tolist()}


def best_offset(path, video_dur, search=30.0):
    """Pick a music start offset (s) that lands a strong downbeat right at t=0.15s."""
    b = analyze(path, 0, search + video_dur)
    if not b["downbeats"]:
        return 0.0
    cands = [d for d in b["downbeats"] if d <= search]
    # prefer the first downbeat after the intro (energy builds), else the first one
    return max(0.0, (cands[min(len(cands) - 1, 4)] if len(cands) > 4 else cands[0]) - 0.15)
