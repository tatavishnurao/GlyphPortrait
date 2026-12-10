# GlyphPortrait

GlyphPortrait renders a portrait out of readable words. A word list is set along
streamlines that follow the structure of the face, so the picture is made of text.
The engine writes an SVG (the master output) and rasterises a PNG from it with resvg.

## Layout

- `glyphforge/pipeline.py`: `render_portrait`, the engine's single render function.
- `glyphforge/prep`, `field`, `lanes`, `tone`, `textfit`, `svg`: the engine's stages.
- `glyphforge/gate`: evaluation metrics and OCR. Used by the harness only.
- `glyphforge/baselines/lanes`: the earlier semantic lane engine, kept as a frozen comparator. The engine does not import it.
- `glyphforge/baselines/halftone.py`: the naive control, the engine's words and canvas in straight rows with no orientation field.
- `glyphforge/typography`: the older word-packing engine behind `cli.py` and `app.py`. Raster (PNG) output only.
- `legacy/`: quarantined code (flow layout, Goku recipe, stubs). Not part of the package.

## Install

```bash
pip install -e ".[dev]"            # core: numpy, opencv, Pillow, resvg-py, fonttools
pip install -e ".[segmentation]"   # optional: rembg masks (pulls onnxruntime)
pip install -e ".[demo]"           # optional: Gradio UI (app.py)
```

Models (face detector, face recogniser, OCR, person segmentation) download on first use.
Set `GLYPHPORTRAIT_OFFLINE=1` to block downloads; a model that is not cached then raises an error.

## Render (streamline engine)

```python
from pathlib import Path
from glyphforge.pipeline import RenderOptions, render_portrait

result = render_portrait(Path("photo.jpg"), "portrait, light, shadow", Path("out"), RenderOptions(seed=7))
print(result.svg_path, result.png_path)
```

There is no command-line entry point for this engine yet.

## Other entry points

- `python cli.py --input photo.jpg --words "word1, word2" --output out.png`: the older typography engine. Writes PNG only.
- `python app.py`: Gradio UI for the same older engine (needs the `demo` extra).
- `python scripts/render_semantic_micrography.py --input photo.jpg --prompt "word1, word2" --out-dir out`: the frozen baseline lane engine.
- `python scripts/evaluate.py --engine streamlines`: renders and scores an image set. Writes `data/eval/results/` and rewrites `docs/evaluation.md` (use `--no-report` to skip the rewrite).

## Test

```bash
pytest          # includes golden-hash checks; use requirements.lock for the pinned environment
ruff check .
python scripts/verify_data.py   # tracked photos against their manifests, no network
```

## Docs

- [docs/limitations.md](docs/limitations.md)
- [docs/evaluation.md](docs/evaluation.md): metrics, targets, results
- [docs/semantic_micrography.md](docs/semantic_micrography.md): the frozen baseline
- [docs/algorithm.md](docs/algorithm.md)
- [Architecture](docs/architecture/README.md)
