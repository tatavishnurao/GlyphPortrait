# GlyphPortrait

A photo of a person and some words become a portrait made of those words. The lines of text follow the shape of the
face, and light and shadow come from the size, weight and brightness of the letters. The output is an SVG with real
text on curved paths, and a PNG made from it. It runs on a CPU, and rendering never uses the network.

![Frederick Douglass, drawn with the words of data/eval/words.txt](docs/gallery/frederick_douglass.png)

**Choose between the face and the text.**

- **The default shows the face, but its text needs zoom.** Eyes, nose and mouth are drawn; at normal size almost none
  of the small words can be read, only the name and the large keywords.
- **`--design rows` is readable, but loses facial detail.** On four evaluation photos OCR read 70% of all words at normal
  size, against 0.2% for the default. The face becomes a lit head shape with little of the eyes, nose and mouth.

## Install

Python 3.10 or newer, in a virtual environment of your choice. On a bare Linux server or in a slim container, OpenCV also
needs the system libraries libGL and GLib (`libgl1` and `libglib2.0-0` on Debian).

```bash
pip install -e .
glyph setup        # once: downloads the face detector and the person model, and checks their hashes
```

## Make a portrait

```bash
glyph render data/eval/images/frederick_douglass.jpg --text data/eval/words.txt --name "Frederick Douglass" --canvas 4x5 --png -o frederick_douglass.svg
```

`--text` is a text file. It can hold:

- **Words or short phrases**, separated by commas or lines. The first three are also drawn large.
- **A story.** A line with a phrase of more than five words is read as prose: its main words are drawn one by one, and
  short words such as "the" are left out.

| Option | Values |
|---|---|
| `--canvas` | `1x1`, `4x5` (default), `3x4`, `2x3`, `9x16`, `16x9`, `a4`, or `WIDTHxHEIGHT` in pixels, 400 or more per side |
| `--name` | drawn once, large, low on the body |
| `--design` | `named` (default), `plain`: small words only, without a large name, large keywords or outline band, or `rows`: larger text in straight rows, with a large name and keywords; most words can be read at normal size, but fine facial detail is lost; not evaluated against the win rule |
| `--outline` | With `--design rows` only: brighter letters along the edge of the person |
| `--mode` | `both` (default), `outline` or `body`: the part of the person that is filled. `outline` and `body` need the `named` design |
| `--color` | `mono` (default) or `photo`: a few blurred colours from the photo |
| `--name-position` | `lower` (default) or `chest` |
| `--png` | also writes a PNG |

The photo is cropped or padded to the canvas, never stretched. A photo or text that cannot be used gives a one-line error
and exit code 2.

### Web page

```bash
pip install -e ".[demo]"
python app.py      # opens on this computer only, http://127.0.0.1:7860
```

### From Python

```python
from pathlib import Path
from glyphforge.pipeline import RenderOptions
from glyphforge.render import render

render(
    Path("photo.jpg"),
    "portrait, light, shadow",
    Path("out.svg"),
    canvas="4x5",
    options=RenderOptions(name="Ada"),
    png=True,
)
```

The command line, the web page and this function give the same SVG.

## Results

The test compares the portrait with the same words in straight rows (the "masked halftone"). Both get the same photo, words, canvas and mask. To win, the engine must be better on the mean
**and** on more than half of the photos for three picture metrics, and must not be harder to read by OCR.

**The default design does not pass this test.** 15 evaluation photos, engine v halftone, photos won in brackets:

| Design | Face error (lower is better) | Edges | Blurred picture | OCR at 4x | Result |
|---|---|---|---|---|---|
| Default (`named`), with names | 14.050 v 13.380 (8) | 0.810 v 0.790 (9) | 0.965 v 0.959 (12) | 0.9867 v 0.9869 | **fails** |
| Option `--design plain`, no names | 13.220 v 13.422 (9) | 0.838 v 0.792 (13) | 0.970 v 0.960 (12) | 0.9891 v 0.9869 | passes |

**This test does not show that following the face helps.** The straight rows are coarser: 100 on the long side against
the engine's 230. With 230 straight rows the comparison turns around:

| 15 evaluation photos, with names | Face error (lower is better) | Edges | Blurred picture | OCR at 4x | OCR at normal size |
|---|---|---|---|---|---|
| Default engine | 14.050 | 0.810 | 0.965 | 0.9867 | 0.1% |
| Straight rows, 100 (the test) | 13.380 | 0.790 | 0.959 | **0.9869** | **74%** |
| Straight rows, 230 (reported only) | **9.218** | **0.901** | **0.976** | 0.9444 | 0% |

Straight rows as fine as the engine's lines are closer to the photo on every deciding picture metric, and harder to
read. What the engine offers is its look and easier reading at that fineness, not a closer picture.

**Most of the text cannot be read without zooming in.** At normal size OCR reads 74% of the words in the 100 straight
rows and 0.1% in the portrait, whose body text is much smaller. The test does not count this: it reads words of every size
at 4x zoom, and at normal size only the name and the large keywords. Each figure is from a sample of up to 300 words per
photo.

**These scores are historical.** They are kept as they were recorded, but they cover photos that are no longer in this
repository, so the original sets cannot be fully reproduced. Of the 15 evaluation photos, 8 are still here; of the 14
holdout photos, 11. The others were removed because their licence was not checked or their rights are in doubt, and one
was withdrawn by its owner.

More about the test result:

- **The engine is better on edges and on the blurred picture than the 100 rows, and worse on face brightness.** The large outline band
  costs the most on the face.
- **The pass of the plain design is thin.** Its lead on face error is about as large as the change from starting the
  word list at another word. It passes in 3 of 5 word orders. It also has no
  words that can be read at normal size.
- **The large words are machine-readable when located.** On 15 of 15 photos OCR reads the name and the three large
  keywords at normal size, after looking up where they are and stretching their contrast. This does not say that a
  person sees them at a glance, and it cannot detect a word that is too dim.
- **No holdout run and no sealed evaluation.** The default already fails on the evaluation photos, so it was not run on
  the holdout. An earlier holdout pass, of an older version, was measured with a text offset bug and does not count.
  The evaluation photos were also used for tuning, so even their results are not a clean test.

All results, failures included: [docs/evaluation.md](docs/evaluation.md). A report page can be made from the result files
(in a clone of this repository):

```bash
python -m glyphforge.report \
  --engine data/eval/results/streamlines_freeze-2026-12-25-names.json \
  --control data/eval/results/masked-halftone_freeze-2026-12-25-names.json \
  --readability data/eval/results/readability_streamlines_freeze-2026-12-25-names.json \
  --out report.html
```

## Develop

```bash
pip install -e ".[dev]"
glyph setup --all                # also the models of the evaluation and the tests, 70 MB
pytest -n auto                   # use -n 4 on a machine with 8 GB of memory
ruff check .
python scripts/verify_data.py    # tracked photos against their manifests, no network
```

The golden files need Python 3.13 and the exact versions of the lock file:
`pip install -r requirements.lock && pip install --no-deps -e .`

**16 tests also depend on the type of CPU.** OpenCV uses different code on different processors. Some lines
of the drawing then move, and the words in them shift. These tests have the marker `cpu_exact`: 8 compare the drawing byte by byte, and 8 compute the recorded
metrics again. They run by default. Only the hosted CI runners skip them, because their CPU type can change from run to run.
If only these tests fail on your machine, the CPU is the likely reason.

- [How it works](docs/architecture/README.md): the stages and the files behind them
- [Limitations](docs/limitations.md)
- [Photos, sources and licences](data/README.md)
- [The frozen baseline engine](docs/semantic_micrography.md)

`cli.py` in the root folder and `glyphforge/typography` are an older engine that packs words in straight lines. They
are kept for comparison; use `glyph render`.

## Licence

The code is under the [MIT licence](LICENSE). The photos and the fonts are not: see
[photos, sources and licences](data/README.md) and the [font licence](glyphforge/assets/fonts/OFL.txt).
