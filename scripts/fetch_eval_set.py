"""Build or verify the public evaluation set in data/eval/.

Every public image is a Wikimedia Commons file whose license is read from the
Commons API at fetch time and recorded in data/eval/manifest.json. Images are
stored resized to a 1400 px long edge so every engine sees the same input.

    python scripts/fetch_eval_set.py            # download missing files, verify hashes
    python scripts/fetch_eval_set.py --refresh  # re-query Commons and rewrite the manifest
    python scripts/fetch_eval_set.py --dev      # also fetch the tuning images (data/dev/)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
MANIFEST = EVAL_DIR / "manifest.json"
LONG_EDGE = 1400
USER_AGENT = "GlyphPortrait-eval/0.1 (https://github.com/tatavishnurao/GlyphPortrait)"

# Fixed public set. Chosen for variety: color/B&W/painting, skin tone, age,
# gender, lighting, background clutter, and one known mask failure (astronaut).
PUBLIC_SET: list[tuple[str, str, list[str]]] = [
    (
        "astronaut_collins",
        "File:Commander Eileen Collins - GPN-2000-001177.jpg",
        ["color", "busy_background", "mask_hard"],
    ),
    ("mae_jemison", "File:Mae Carol Jemison.jpg", ["color", "studio"]),
    ("guion_bluford", "File:Guion Bluford.jpg", ["color", "studio"]),
    ("kalpana_chawla", "File:Kalpana Chawla, NASA photo portrait in orange suit.jpg", ["color", "studio"]),
    ("barack_obama", "File:President Barack Obama.jpg", ["color", "busy_background"]),
    # michelle_obama removed 2026-12-10 (licence not cleared): see data/DECISIONS.md. Do not re-add.
    ("abraham_lincoln", "File:Abraham Lincoln O-77 matte collodion print.jpg", ["bw", "historic"]),
    ("frederick_douglass", "File:Frederick Douglass (circa 1879).jpg", ["bw", "historic"]),
    ("albert_einstein", "File:Einstein 1921 by F Schmutzer - restoration.jpg", ["bw", "historic"]),
    ("marie_curie", "File:Marie Curie c. 1920s.jpg", ["bw", "historic"]),
    ("harriet_tubman", "File:Harriet Tubman by Squyer, NPG, c1885.jpg", ["bw", "historic"]),
    ("migrant_mother", "File:Lange-MigrantMother02.jpg", ["bw", "occlusion", "busy_background"]),
    ("mona_lisa", "File:Mona Lisa, by Leonardo da Vinci, from C2RMF retouched.jpg", ["painting"]),
    ("pearl_earring", "File:1665 Girl with a Pearl Earring.jpg", ["painting", "dark_background", "three_quarter"]),
    ("van_gogh", "File:Vincent van Gogh - Self-Portrait - Google Art Project (454045).jpg", ["painting", "textured"]),
]

# Development images used while tuning. Never scored in the published table,
# so the evaluation set stays unseen until thresholds are committed.
DEV_SET: list[tuple[str, str, list[str]]] = [
    ("sally_ride", "File:Sally Ride (1984).jpg", ["color", "studio"]),
    ("ellen_ochoa", "File:Ellen Ochoa.jpg", ["color", "studio"]),
    ("sunita_williams", "File:Sunita Williams.jpg", ["color", "studio"]),
    ("neil_armstrong", "File:Neil Armstrong pose.jpg", ["color", "busy_background"]),
    ("hildegard_knef", "File:Hildegard Knef tijdens TV-opname, Bestanddeelnr 922-2013.jpg", ["bw", "cc0"]),
]

# The repository owner's own photo. The file is committed by the owner; it is not fetched.
OWN_SET: list[dict[str, object]] = [
    {
        "id": "vishnu",
        "file": "images/vishnu.jpg",
        "source": "Repository owner's own photo",
        "license": "Own photo of the repository owner, published in this repository with the owner's permission",
        "author": "Tata Vishnu Rao",
        "tags": ["color", "plain_background", "own"],
    }
]


def _strip_html(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def _commons_info(title: str) -> dict[str, object]:
    query = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size",
        "iiurlwidth": str(LONG_EDGE),
        "titles": title,
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    payload = json.load(urllib.request.urlopen(request, timeout=60))
    page = next(iter(payload["query"]["pages"].values()))
    info = page["imageinfo"][0]
    meta = info["extmetadata"]
    return {
        "page_url": info["descriptionurl"],
        "download_url": info["thumburl"] if info["width"] > LONG_EDGE else info["url"],
        "license": _strip_html(meta.get("LicenseShortName", {}).get("value", "")),
        "author": _strip_html(meta.get("Artist", {}).get("value", "")),
        "original_size": [info["width"], info["height"]],
    }


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=120).read()


def _store(data: bytes, path: Path) -> str:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    scale = LONG_EDGE / max(image.size)
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=90)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reviewed_fields(manifest: Path) -> dict[str, dict[str, object]]:
    """Hand-maintained fields that a refresh must keep: licence review and appearance tags."""
    if not manifest.exists():
        return {}
    images = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    return {e["id"]: {k: e[k] for k in ("licence_status", "appearance") if k in e} for e in images}


def refresh() -> None:
    entries: list[dict[str, object]] = []
    reviewed = _reviewed_fields(MANIFEST)
    for image_id, title, tags in PUBLIC_SET:
        info = _commons_info(title)
        if "public domain" not in str(info["license"]).lower() and "cc0" not in str(info["license"]).lower():
            raise SystemExit(f"{title}: license is {info['license']!r}, not public domain or CC0")
        path = EVAL_DIR / "images" / f"{image_id}.jpg"
        sha = _store(_download(str(info["download_url"])), path)
        entries.append(
            {
                "id": image_id,
                "file": f"images/{image_id}.jpg",
                "commons_title": title,
                **info,
                "tags": tags,
                "sha256": sha,
                **reviewed.get(image_id, {}),
            }
        )
        print(f"{image_id}: {info['license']}")
    for own in OWN_SET:
        path = EVAL_DIR / str(own["file"])
        if not path.exists():
            raise SystemExit(f"missing own photo {path}; copy it there first")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({**own, "sha256": sha, **reviewed.get(str(own["id"]), {})})
    MANIFEST.write_text(json.dumps({"long_edge": LONG_EDGE, "images": entries}, indent=2) + "\n", encoding="utf-8")


def fetch_dev() -> None:
    dev_dir = ROOT / "data" / "dev"
    entries = []
    for image_id, title, tags in DEV_SET:
        info = _commons_info(title)
        path = dev_dir / "images" / f"{image_id}.jpg"
        if not path.exists():
            _store(_download(str(info["download_url"])), path)
        entries.append({"id": image_id, "file": f"images/{image_id}.jpg", "commons_title": title, **info, "tags": tags})
        print(f"dev {image_id}: {info['license']}")
    (dev_dir / "manifest.json").write_text(
        json.dumps({"long_edge": LONG_EDGE, "images": entries}, indent=2) + "\n", encoding="utf-8"
    )


def verify() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = 0
    for entry in manifest["images"]:
        path = EVAL_DIR / entry["file"]
        if not path.exists() and "download_url" in entry:
            _store(_download(entry["download_url"]), path)
        if not path.exists():
            print(f"MISSING {entry['id']}")
            bad += 1
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        # Re-encoded downloads can differ by JPEG encoder version; report rather than fail hard.
        status = "ok" if sha == entry["sha256"] else "hash differs (re-encoded?)"
        print(f"{entry['id']}: {status}")
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="Re-query Commons and rewrite the manifest.")
    parser.add_argument("--dev", action="store_true", help="Also fetch the development (tuning) images into data/dev/.")
    args = parser.parse_args()
    if args.dev:
        fetch_dev()
    if args.refresh:
        refresh()
    sys.exit(1 if verify() else 0)


if __name__ == "__main__":
    main()
