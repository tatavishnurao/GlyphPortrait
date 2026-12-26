"""Write the comparisons as one self-contained HTML page."""

from __future__ import annotations

import base64
import io
import re
from html import escape
from pathlib import Path
from statistics import mean

from PIL import Image

from glyphforge.gate.freeze import DECIDING, DECIDING_SET, LEGIBILITY
from glyphforge.report.data import PLACEHOLDER, Comparison

LABELS = {
    "target_face_mae": ("Face MAE", "lower is better"),
    "target_edge": ("Edge overlap", "higher is better"),
    "target_blur_r": ("Blur-compare", "higher is better"),
    "target_ssim": ("SSIM", "higher is better"),
    LEGIBILITY: ("OCR word recovery at 4x", "mean must not be lower"),
}
DIGITS = {"target_face_mae": 2}  # every other metric gets 4
IMAGE_HEIGHT = 800
# The folders of a full path, Unix, Windows or network. A folder name may hold spaces, but not at its ends.
_FOLDER = r"[^\\/'\"<>|:*?,;\s](?:[^\\/'\"<>|:*?,;\n]*[^\\/'\"<>|:*?,;\s])?[\\/]+"
FULL_PATH = re.compile(rf"(?<![\w.~])(?:[A-Za-z]:[\\/]+(?:{_FOLDER})*|~?[\\/]+(?:{_FOLDER})+)")

CSS = """
:root { color-scheme: light dark; --bg: #fff; --ink: #1b1f24; --muted: #59626d; --line: #d5dae0; --accent: #a13d0b; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #15181b; --ink: #e4e7ea; --muted: #a0a9b3; --line: #343a41; --accent: #f2a071; }
}
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 76rem; padding: 1.5rem 1rem 4rem; background: var(--bg); color: var(--ink);
  font: 15px/1.5 system-ui, sans-serif; }
h1 { font-size: 1.5rem; margin: 0 0 .5rem; }
h2 { font-size: 1.2rem; margin: 3rem 0 .5rem; padding-top: 1rem; border-top: 2px solid var(--ink); overflow-wrap: anywhere; }
h3 { font-size: 1rem; margin: 2rem 0 .25rem; }
p { margin: .35rem 0; max-width: 46rem; overflow-wrap: anywhere; }
.result { font-size: 1.05rem; }
.note, small { color: var(--muted); font-size: .85rem; }
.scroll { overflow-x: auto; margin: .75rem 0; }
table { border-collapse: collapse; font-size: .85rem; font-variant-numeric: tabular-nums; }
th, td { padding: .3rem .6rem; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top;
  white-space: nowrap; }
thead th { vertical-align: bottom; font-weight: 600; }
tbody th { font-weight: 400; position: sticky; left: 0; background: var(--bg); }
tbody th small { display: block; white-space: normal; max-width: 13rem; overflow-wrap: anywhere; }
.n { text-align: right; }
.group { border-left: 1px solid var(--line); }
.lost { color: var(--accent); font-weight: 600; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 17rem), 1fr)); gap: 1.5rem 1rem; }
figure { margin: 0; }
.pair { position: relative; }
.pair img { display: block; width: 100%; height: auto; }
.pair img + img { position: absolute; inset: 0; height: 100%; clip-path: inset(0 0 0 var(--cut, 50%)); }
input { width: 100%; accent-color: var(--accent); }
input:focus-visible, .scroll:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
figcaption { font-size: .85rem; }
"""


def _pair(key: str, a: float | None, b: float | None) -> tuple[str, str]:
    """Two values with the same digits: enough of them to tell the two apart when they differ."""
    digits = DIGITS.get(key, 4)
    if a is not None and b is not None:
        while a != b and digits < 12 and f"{a:.{digits}f}" == f"{b:.{digits}f}":
            digits += 1
    return tuple("–" if v is None else f"{v:.{digits}f}" for v in (a, b))


def _clean(message: object) -> str:
    """Text from a file, with every full path cut to its file name."""
    return escape(FULL_PATH.sub("", str(message)))


def _passed(value: bool) -> str:
    return "pass" if value else '<span class="lost">fail</span>'


def _conditions(c: Comparison) -> str:
    body = []
    for key, m in [*c.verdict["metrics"].items(), (LEGIBILITY, c.verdict["legibility"])]:
        label, direction = LABELS[key]
        a, b = _pair(key, m["engine_mean"], m["baseline_mean"])
        won = f"{m['wins']} of {m['photos']}" if "wins" in m else "–"
        result = _passed(m["passed"]) if key in DECIDING or key == LEGIBILITY else "reported only"
        if m.get("engine_unscored") and key in DECIDING:
            result += f"; not scored: {escape(', '.join(m['engine_unscored']))}"
        body.append(
            f'<tr data-key="{key}"><th scope="row">{label}<small>{direction}</small></th><td class="n">{a}</td>'
            f'<td class="n">{b}</td><td class="n">{won}</td><td>{result}</td></tr>'
        )
    head = '<th scope="col">Condition</th><th scope="col" class="n">Engine mean</th>'
    head += '<th scope="col" class="n">Halftone mean</th><th scope="col" class="n">Photos won</th><th scope="col">Result</th>'
    return _scroll(f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>", "Win rule conditions")


def _scroll(table: str, label: str) -> str:
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{label}"><table>{table}</table></div>'


def _photo_row(c: Comparison, photo: str) -> str:
    notes = [f"{arm} error: {_clean(message)}" for arm, message in c.errors(photo)]
    if photo in c.not_shown:
        notes.append(f"image not shown: {escape(c.not_shown[photo])}")
    cells = [f'<th scope="row">{escape(photo)}{"".join(f"<small>{n}</small>" for n in notes)}</th>']
    engine, control = c.engine_rows[photo], c.control_rows[photo]
    for key in (*DECIDING, LEGIBILITY):
        a, b = _pair(key, engine.get(key), control.get(key))
        cells.append(f'<td class="n group">{a}</td><td class="n">{b}</td>')
        if key in DECIDING:
            result = c.result(photo, key)
            style = "won" if result == "won" else "lost"
            cells.append(f'<td class="{style}">{result}</td>')
    readable = "not measured"
    if c.readability:
        readable = "yes" if c.readability["per_image"][photo]["readable"] else '<span class="lost">no</span>'
    cells.append(f'<td class="group">{readable}</td><td class="n">{c.won(photo)} of {len(DECIDING)}</td>')
    return f'<tr data-photo="{escape(photo)}">{"".join(cells)}</tr>'


def _photo_table(c: Comparison, photos: list[str], label: str) -> str:
    """The one table format for photos: wins, losses and errors all use it."""
    top = "".join(
        f'<th scope="colgroup" colspan="3" class="group">{LABELS[k][0]}<br><small>{LABELS[k][1]}</small></th>'
        for k in DECIDING
    )
    sub = '<th scope="col" class="n group">Engine</th><th scope="col" class="n">Halftone</th>'
    metric = sub + '<th scope="col">Result</th>'
    head = (
        f'<tr><th rowspan="2" scope="col">Photo</th>{top}'
        '<th scope="colgroup" colspan="2" class="group">OCR at 4x<br><small>word recovery</small></th>'
        '<th rowspan="2" scope="col" class="group">1x readable</th>'
        '<th rowspan="2" scope="col" class="n">Metrics won</th></tr>'
        f"<tr>{metric * len(DECIDING)}{sub}</tr>"
    )
    rows = "".join(_photo_row(c, photo) for photo in photos)
    return _scroll(f"<thead>{head}</thead><tbody>{rows}</tbody>", label)


def _embed(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _figure(c: Comparison, photo: str, source_path: Path, render_path: Path) -> str:
    with Image.open(render_path) as render, Image.open(source_path) as source:
        size = (round(render.width * IMAGE_HEIGHT / render.height), IMAGE_HEIGHT)
        before, after = (_embed(im.convert("RGB").resize(size, Image.Resampling.LANCZOS)) for im in (source, render))
    name, box = escape(photo), f'width="{size[0]}" height="{size[1]}"'
    return (
        f'<figure data-photo="{name}"><div class="pair"><img src="{before}" {box} alt="Source photo: {name}">'
        f'<img src="{after}" {box} alt="Render: {name}"></div>'
        f'<input type="range" min="0" max="100" value="50" aria-label="{name}: share of the source photo shown" '
        "oninput=\"this.previousElementSibling.style.setProperty('--cut', this.value + '%')\">"
        f"<figcaption>{name}: engine better on {c.won(photo)} of {len(DECIDING)} deciding metrics</figcaption></figure>"
    )


def _all_words_at_1x(c: Comparison) -> str:
    """Reported only: neither rule counts it, so a pass would not show that one arm is far harder to read."""
    key = "ocr_word_recovery_z1"
    arms = [[row.get(key) for row in rows.values()] for rows in (c.engine_rows, c.control_rows)]
    if not all(isinstance(value, (int, float)) for arm in arms for value in arm):
        return "<p>All words at normal size (1x): not measured on every photo.</p>"
    engine, halftone = (f"{100 * mean(arm):.1f}%" for arm in arms)
    return (
        f"<p>All words at normal size (1x), not counted by either rule: OCR reads {engine} in the engine and "
        f"{halftone} in the halftone.</p>"
    )


def _verdict_section(c: Comparison) -> str:
    image_set = str(c.engine.get("image_set"))
    lines = [f'<p class="result">Win rule: <strong>{"PASS" if c.verdict["passed"] else "FAIL"}</strong></p>']
    if c.readability:
        r = c.readability
        result = f"<strong>{'PASS' if r['passed'] else 'FAIL'}</strong> ({r['readable']} of {r['photos']} photos)"
    else:
        result = "not measured (no readability file given)"
    lines.append(f'<p class="result">1x readability rule: {result}</p>')
    lines.append(_all_words_at_1x(c))
    if c.engine.get("gated") is False:
        lines.append("<p><strong>ungated style</strong>: this result does not count for the gate.</p>")
    elif c.engine.get("gated") is not True:
        lines.append("<p>gate status not recorded in the engine file</p>")
    decides = ""
    if image_set != DECIDING_SET:
        decides = (
            f" The win rule is decided on the {DECIDING_SET} set, not on this one: this page alone is not a final pass."
        )
    lines.append(f"<p>Set: {escape(image_set)}, {len(c.engine_rows)} photos.{decides}</p>")
    named = ", ".join(f"{arm} {({True: 'yes', False: 'no', None: 'unknown'})[flag]}" for arm, flag in c.named.items())
    lines.append(f"<p>Names in the words: {named}.</p>")
    if c.placeholders:
        count, total = c.placeholders
        lines.append(
            f"<p>{count} of {total} names in data/holdout/names.json are the placeholder &quot;{PLACEHOLDER}&quot;: "
            "the photo's source names nobody.</p>"
        )
    for arm, summary in (("Engine", c.engine), ("Halftone", c.control)):
        if summary.get("note"):
            lines.append(f'<p class="note">{arm} note: {_clean(summary["note"])}</p>')
    return "".join(lines) + _conditions(c)


def _comparison(c: Comparison, n: int) -> str:
    lost, barely = c.losses(), c.smallest_lead()
    errored = sum(bool(c.errors(photo)) for photo in lost)
    title = f"{c.engine.get('engine')} ({c.engine.get('tag')}) v masked halftone ({c.control.get('tag')})"
    figures = "".join(_figure(c, photo, *paths) for photo, paths in c.images.items())
    parts = {
        "verdict": _verdict_section(c),
        "photos": f"<h3>All photos</h3>{_photo_table(c, list(c.engine_rows), 'All photos')}",
        "barely": "<h3>Does not help: the smallest lead over the halftone</h3>"
        "<p>Rule: of the photos where the engine is better on all three deciding metrics, the one with the smallest "
        "lead. The lead on a metric is the gap to the halftone divided by the mean gap on that metric over all scored "
        "photos. The lead of a photo is the smallest of its three.</p>"
        + (
            _photo_table(c, [barely], "Smallest lead")
            if barely
            else "<p>No photo: the engine is not better on all three metrics on any photo.</p>"
        ),
        "lost": f"<h3>Failures: {len(lost)} of {len(c.engine_rows)} photos, {errored} with an error</h3>"
        "<p>Every photo where the engine is not better on all three deciding metrics, or where a render failed. "
        "A tie is not a win.</p>" + (_photo_table(c, lost, "Failures") if lost else ""),
        "images": f"<h3>Source photo and render: {len(c.images)} of {len(c.engine_rows)} photos</h3>"
        "<p>All photos with a cleared licence and a render, in file order. Move the slider, or use the arrow keys, to "
        f'uncover the source photo.</p><div class="gallery">{figures}</div>',
    }
    sections = "".join(f'<section id="c{n}-{name}">{html}</section>' for name, html in parts.items())
    return f"<h2>{_clean(title)}</h2>{sections}"


def build_page(comparisons: list[Comparison]) -> str:
    sealed = any(c.engine.get("image_set") == "sealed" for c in comparisons)
    sources = dict.fromkeys(source for c in comparisons for source in c.sources)
    files = "".join(
        f'<tr><th scope="row">{escape(name)}</th><td><code>{sha[:16]}</code></td></tr>' for name, sha in sources
    )
    policy = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GlyphPortrait evaluation</title>
<style>{CSS}</style>
</head>
<body>
<h1>GlyphPortrait evaluation</h1>
<p>Portraits made of words, scored against a masked halftone made of the same words. Every number is read from the
result files listed at the end, or is the gate's verdict on them.</p>
{"" if sealed else "<p>Sealed set: no sealed evaluation.</p>"}
<!-- interpretation -->
{"".join(_comparison(c, n) for n, c in enumerate(comparisons, 1))}
<h2>How to read the tables</h2>
<p>Win rule: on each of the three deciding metrics the engine needs a better mean and a win on more than half of all
photos, and its mean OCR word recovery at 4x must not be lower than the halftone's.</p>
<p>1x readable: the name and the top three keywords are machine-readable at 1x when located. Each word's position is
looked up in the SVG, and the word is cropped, straightened and stretched in contrast before OCR. The score does not
measure what a person sees, and it cannot detect a word that is too dim.</p>
<h2>Result files</h2>
{_scroll(f'<thead><tr><th scope="col">File</th><th scope="col">sha256, first 16</th></tr></thead><tbody>{files}</tbody>', "Result files")}
</body>
</html>
"""
