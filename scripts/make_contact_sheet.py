"""Side-by-side contact sheet of the evaluation renders: source | render | render blurred.

    python scripts/evaluate.py --engine streamlines   # writes outputs/eval/streamlines/current/
    python scripts/make_contact_sheet.py              # -> docs/gallery/contact_sheet.jpg

The committed sheet shows the 2026-12-25 freeze: --renders outputs/eval/streamlines/freeze-2026-12-25-names
--results data/eval/results/streamlines_freeze-2026-12-25-names.json

The blurred column uses the same blur as the tone metric (sigma = face width / 30),
so it shows what "tone r" compares. Only cleared photos of the public set are used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from glyphforge.svg.fonts import BUNDLED_FAMILY, resolve_font_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--renders", type=Path, default=ROOT / "outputs" / "eval" / "streamlines" / "current")
    parser.add_argument("--results", type=Path, default=ROOT / "data" / "eval" / "results" / "streamlines_current.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "gallery" / "contact_sheet.jpg")
    parser.add_argument("--cell", type=int, default=300, help="Height of each panel in px.")
    args = parser.parse_args()

    results = {r["id"]: r for r in json.loads(args.results.read_text(encoding="utf-8"))["per_image"]}
    manifest = json.loads((ROOT / "data" / "eval" / "manifest.json").read_text(encoding="utf-8"))
    font = __import__("PIL.ImageFont", fromlist=["truetype"]).truetype(str(resolve_font_file(BUNDLED_FAMILY, 600)), 18)
    rows = []
    for entry in manifest["images"]:
        if entry["licence_status"] != "cleared":  # the sheet shows the photo itself
            continue
        row = results.get(entry["id"], {})
        png = args.renders / entry["id"] / "portrait.png"
        src = np.array(Image.open(ROOT / "data" / "eval" / entry["file"]).convert("RGB"))
        if row.get("error") or not png.exists():
            ren = np.zeros_like(src)
            blur = ren
        else:
            ren = np.array(Image.open(png).convert("RGB"))
            src = cv2.resize(src, (ren.shape[1], ren.shape[0]), interpolation=cv2.INTER_AREA)
            fw = row.get("source_face_box", [0, 0, ren.shape[1] / 6, 0])[2]
            blur = cv2.GaussianBlur(ren, (0, 0), max(1.0, fw / 30))
            blur = cv2.normalize(blur, None, 0, 255, cv2.NORM_MINMAX)
        panels = [
            cv2.resize(p, (round(p.shape[1] * args.cell / p.shape[0]), args.cell), interpolation=cv2.INTER_AREA)
            for p in (src, ren, blur)
        ]
        strip = Image.fromarray(np.hstack(panels))
        draw = ImageDraw.Draw(strip)
        if row.get("error"):
            label = f"{entry['id']}  FAILED: {row['error'][:60]}"
        else:
            label = f"{entry['id']}  tone r {row.get('face_tone_r', 0):.2f}  SFace {row.get('sface_forced', 0):.2f}  OCR4x {row.get('ocr_word_recovery_z4', 0):.2f}"
        draw.rectangle((0, 0, strip.width, 26), fill=(0, 0, 0))
        draw.text((8, 3), label, fill=(255, 255, 255), font=font)
        rows.append(strip)
    # Two strips per row.
    width = max(r.width for r in rows)
    sheet_rows = [rows[i : i + 2] for i in range(0, len(rows), 2)]
    sheet = Image.new("RGB", (2 * width, args.cell * len(sheet_rows)), (20, 20, 20))
    for y, pair in enumerate(sheet_rows):
        for x, strip in enumerate(pair):
            sheet.paste(strip, (x * width, y * args.cell))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=85, optimize=True)
    print(f"wrote {args.out.relative_to(ROOT)} ({len(rows)} portraits)")


if __name__ == "__main__":
    main()
