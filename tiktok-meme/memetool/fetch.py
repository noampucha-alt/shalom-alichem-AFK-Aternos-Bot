"""Download clips & images ONLY from legal, free sources:
Pexels, Pixabay, Wikimedia Commons, Internet Archive (public domain).
Every download is logged with license + attribution in media/CREDITS.json.
"""
import json
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

import requests

from .config import MEDIA

UA = "memetool/1.0 (personal Hebrew meme editor; contact via project page)"
S = requests.Session()
S.headers["User-Agent"] = UA


def _get(url, **kw):
    """GET with polite retry on 429/5xx (Wikimedia rate-limits bursts)."""
    for attempt in range(5):
        r = S.get(url, **kw)
        if r.status_code not in (429, 500, 502, 503, 504):
            return r
        wait = float(r.headers.get("Retry-After", 0) or 0) or 2 ** attempt * 2
        time.sleep(min(wait, 30))
    return r

# Licenses we accept from Wikimedia Commons / Archive (everything on Commons is free,
# but we still keep a strict allow-list and record attribution).
FREE_LICENSE = re.compile(r"(public domain|^pd|cc0|cc[- ]by(?!-nc|-nd)|cc[- ]by-sa|no restrictions)", re.I)


def _slug(s, n=40):
    full = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE).strip("_")
    if len(full) <= n:
        return full or "item"
    # truncated: add a short hash so two long titles with the same start don't share one file
    import hashlib
    return f"{full[:n]}_{hashlib.md5(s.encode()).hexdigest()[:6]}"


def _download(url, dest: Path, headers=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _get(url, stream=True, timeout=180, headers=headers or {}) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def _log_credit(entry):
    MEDIA.mkdir(parents=True, exist_ok=True)
    f = MEDIA / "CREDITS.json"
    data = json.loads(f.read_text("utf-8")) if f.exists() else []
    data = [d for d in data if d.get("file") != entry["file"]] + [entry]
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")


def _strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


# ---------------------------------------------------------------- Wikimedia
# Wikimedia asks bots to use its standard thumbnail steps (https://w.wiki/GHai)
WM_STEPS = (3840, 1920, 1280, 960, 500)


def wikimedia(query, kind="image", n=5, width=1920):
    ft = "filetype:bitmap" if kind == "image" else "filetype:video"
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} {ft}", "gsrnamespace": 6, "gsrlimit": max(10, n * 4),
        "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime",
        "iiurlwidth": width,
    }
    r = _get("https://commons.wikimedia.org/w/api.php", params=params, timeout=60)
    r.raise_for_status()
    pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        if len(out) >= n:
            break
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not FREE_LICENSE.search(lic):
            continue
        if kind == "image" and ii.get("width", 0) < 600:
            continue
        url = ii.get("url")
        if kind == "image":
            # pick the largest standard thumbnail step smaller than the original
            w0 = ii.get("width", 0)
            step = next((s for s in WM_STEPS if s <= min(w0, 3840) and s < w0), None)
            if step:
                # .../commons/a/ab/Name.jpg -> .../commons/thumb/a/ab/Name.jpg/1280px-Name.jpg
                base = url.split("?")[0]
                head, name = base.rsplit("/", 1)
                url = head.replace("/commons/", "/commons/thumb/", 1) + f"/{name}/{step}px-{name}"
                if name.lower().endswith((".tif", ".tiff")):
                    url = url.replace(f"/{step}px-{name}", f"/lossy-page1-{step}px-{name}.jpg")
        if not url:
            continue
        ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
        ext = ".jpg" if ext in (".jpeg", ".tif", ".tiff") else ext
        title = p["title"].removeprefix("File:")
        dest = MEDIA / "wikimedia" / f"{_slug(Path(title).stem)}{ext}"
        if not dest.exists():
            try:
                _download(url, dest)
            except requests.HTTPError as e:
                print(f"  ! skipped {title}: {e.response.status_code} (rate limit? try again in a minute)")
                continue
            time.sleep(1.5)  # be polite to Wikimedia
        entry = {
            "file": str(dest.relative_to(MEDIA.parent)), "source": "Wikimedia Commons",
            "title": title, "page": ii.get("descriptionurl"), "license": lic,
            "author": _strip_html(meta.get("Artist", {}).get("value", "")),
            "attribution_required": not re.search(r"public domain|cc0|^pd", lic, re.I),
        }
        _log_credit(entry)
        out.append(entry)
    return out


# ---------------------------------------------------------- Internet Archive
def archive(query, n=3, start=None, dur=None):
    q = (f"({query}) AND mediatype:movies AND "
         "(licenseurl:*publicdomain* OR licenseurl:*creativecommons.org/licenses/by/* "
         "OR collection:prelinger OR collection:feature_films OR collection:publicdomainmovies)")
    r = S.get("https://archive.org/advancedsearch.php", timeout=60, params={
        "q": q, "fl[]": ["identifier", "title", "licenseurl", "year"], "rows": n * 4,
        "output": "json", "sort[]": "downloads desc"})
    r.raise_for_status()
    out = []
    for doc in r.json()["response"]["docs"]:
        if len(out) >= n:
            break
        ident = doc["identifier"]
        md = S.get(f"https://archive.org/metadata/{ident}", timeout=60).json()
        files = [f for f in md.get("files", []) if f["name"].lower().endswith(".mp4")]
        if not files:
            continue
        # prefer the h.264 derivative (good quality, reasonable size)
        files.sort(key=lambda f: (0 if "h.264" in f.get("format", "").lower() else 1,
                                  -int(f.get("size", 0) or 0)))
        fname = files[0]["name"]
        url = f"https://archive.org/download/{ident}/{urllib.parse.quote(fname)}"
        dest = MEDIA / "archive" / f"{_slug(ident)}.mp4"
        try:
            if start is not None or dur is not None:
                # stream only the needed part (no need to download a whole feature film)
                cmd = ["ffmpeg", "-y", "-loglevel", "error"]
                if start is not None:
                    cmd += ["-ss", str(start)]
                cmd += ["-i", url]
                if dur is not None:
                    cmd += ["-t", str(dur)]
                cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "fast", "-c:a", "aac", str(dest)]
                dest.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(cmd, check=True)
            elif not dest.exists():
                _download(url, dest)
        except Exception as e:  # noqa: BLE001
            print(f"  ! could not download {ident}: {e}\n"
                  "    (archive.org serves files from data-node hosts such as dn*.archive.org /"
                  " ia*.us.archive.org - they must be reachable from this network)")
            continue
        entry = {
            "file": str(dest.relative_to(MEDIA.parent)), "source": "Internet Archive",
            "title": md.get("metadata", {}).get("title", ident),
            "page": f"https://archive.org/details/{ident}",
            "license": md.get("metadata", {}).get("licenseurl", "public domain collection"),
            "author": md.get("metadata", {}).get("creator", ""),
            "attribution_required": "creativecommons.org/licenses/by" in str(md.get("metadata", {}).get("licenseurl", "")),
        }
        _log_credit(entry)
        out.append(entry)
    return out


# ------------------------------------------------------------------- Pexels
def pexels(query, kind="video", n=3, orientation="portrait"):
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        raise SystemExit("Pexels needs a free API key: https://www.pexels.com/api/ -> export PEXELS_API_KEY=...")
    h = {"Authorization": key}
    if kind == "video":
        r = S.get("https://api.pexels.com/videos/search", headers=h, timeout=60,
                  params={"query": query, "per_page": n, "orientation": orientation})
        r.raise_for_status()
        items = r.json().get("videos", [])
    else:
        r = S.get("https://api.pexels.com/v1/search", headers=h, timeout=60,
                  params={"query": query, "per_page": n, "orientation": orientation})
        r.raise_for_status()
        items = r.json().get("photos", [])
    out = []
    for it in items[:n]:
        if kind == "video":
            files = [f for f in it["video_files"] if f.get("file_type") == "video/mp4" and f.get("height")]
            # smallest file that is still >= 1920 on the long side, else the biggest
            big = [f for f in files if max(f["width"], f["height"]) >= 1920]
            f = min(big, key=lambda f: f["width"] * f["height"]) if big else max(files, key=lambda f: f["width"] * f["height"])
            url, ext, author = f["link"], ".mp4", it.get("user", {}).get("name", "")
        else:
            url, ext, author = it["src"]["original"], ".jpg", it.get("photographer", "")
        dest = MEDIA / "pexels" / f"{_slug(query)}_{it['id']}{ext}"
        if not dest.exists():
            _download(url, dest)
        entry = {"file": str(dest.relative_to(MEDIA.parent)), "source": "Pexels", "page": it.get("url"),
                 "license": "Pexels License (free to use, no attribution required)", "author": author,
                 "attribution_required": False}
        _log_credit(entry)
        out.append(entry)
    return out


# ------------------------------------------------------------------ Pixabay
def pixabay(query, kind="video", n=3):
    key = os.environ.get("PIXABAY_API_KEY")
    if not key:
        raise SystemExit("Pixabay needs a free API key: https://pixabay.com/api/docs/ -> export PIXABAY_API_KEY=...")
    base = "https://pixabay.com/api/videos/" if kind == "video" else "https://pixabay.com/api/"
    r = S.get(base, timeout=60, params={"key": key, "q": query, "per_page": max(3, n), "safesearch": "true"})
    r.raise_for_status()
    out = []
    for it in r.json().get("hits", [])[:n]:
        if kind == "video":
            v = it["videos"]
            f = v.get("large") if v.get("large", {}).get("url") else v["medium"]
            url, ext = f["url"], ".mp4"
        else:
            url, ext = it.get("largeImageURL") or it["webformatURL"], ".jpg"
        dest = MEDIA / "pixabay" / f"{_slug(query)}_{it['id']}{ext}"
        if not dest.exists():
            _download(url, dest)
        entry = {"file": str(dest.relative_to(MEDIA.parent)), "source": "Pixabay", "page": it.get("pageURL"),
                 "license": "Pixabay Content License (free to use, no attribution required)",
                 "author": it.get("user", ""), "attribution_required": False}
        _log_credit(entry)
        out.append(entry)
    return out


def run(query, source, kind, n, start=None, dur=None):
    fn = {"wikimedia": lambda: wikimedia(query, kind, n),
          "archive": lambda: archive(query, n, start, dur),
          "pexels": lambda: pexels(query, kind, n),
          "pixabay": lambda: pixabay(query, kind, n)}[source]
    res = fn()
    if not res:
        print("Nothing found with a free license. Try another query/source.")
    for e in res:
        att = "  [attribution required - credit in caption]" if e.get("attribution_required") else ""
        print(f"  {e['file']}\n     {e['license']} | {e.get('author', '')[:60]}{att}\n     {e.get('page')}")
    return res
