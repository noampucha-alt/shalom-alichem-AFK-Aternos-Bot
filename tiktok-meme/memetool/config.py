"""Paths and global constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
MODELS = ASSETS / "models"
MEDIA = ROOT / "media"          # downloaded source material
OUT = ROOT / "out"              # renders, previews, QA reports

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 30

GF = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONT_FILES = {
    # key: (url, local file name)
    "heebo": (GF + "heebo/Heebo%5Bwght%5D.ttf", "Heebo[wght].ttf"),
    "rubik": (GF + "rubik/Rubik%5Bwght%5D.ttf", "Rubik[wght].ttf"),
    "rubik-italic": (GF + "rubik/Rubik-Italic%5Bwght%5D.ttf", "Rubik-Italic[wght].ttf"),
    "frank": (GF + "frankruhllibre/FrankRuhlLibre%5Bwght%5D.ttf", "FrankRuhlLibre[wght].ttf"),
    "playfair": (GF + "playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf", "PlayfairDisplay[wght].ttf"),
    "playfair-italic": (GF + "playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf", "PlayfairDisplay-Italic[wght].ttf"),
    "cormorant": (GF + "cormorant/Cormorant%5Bwght%5D.ttf", "Cormorant[wght].ttf"),
    "cormorant-italic": (GF + "cormorant/Cormorant-Italic%5Bwght%5D.ttf", "Cormorant-Italic[wght].ttf"),
}
FONT_LICENSES = {
    "heebo": GF + "heebo/OFL.txt", "rubik": GF + "rubik/OFL.txt",
    "frankruhllibre": GF + "frankruhllibre/OFL.txt", "playfairdisplay": GF + "playfairdisplay/OFL.txt",
    "cormorant": GF + "cormorant/OFL.txt",
}

MP = "https://storage.googleapis.com/mediapipe-models/"
MODEL_FILES = {
    "face_landmarker.task": MP + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "selfie_multiclass.tflite": MP + "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    "lama_fp32.onnx": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
}
# rembg downloads its own models (to ~/.rembg) on first use.
REMBG_MODEL = "birefnet-portrait"      # best for head-and-shoulders portraits
REMBG_FALLBACK = "isnet-general-use"
