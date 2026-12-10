# GlyphPortrait Limitations

## Streamline engine (`glyphforge/pipeline.py`)

- Output is an SVG master. Text follows curved streamlines (`<textPath>`), so it is not axis-aligned. The PNG is rasterised from the SVG with resvg.
- The subject mask must pass a quality gate. If no candidate passes, the render fails with an error that lists each attempt. It does not render with a bad mask. A manual mask is gated too.
- Face-guided segmentation needs a detected face. Without one, the mask gate can fail.
- Face-recognition scores drift slightly between runs of identical code (about 2e-4 in the characterization replay).
- Models download on first use (face detector, face recogniser, OCR, person segmentation) unless `GLYPHPORTRAIT_OFFLINE=1` is set.
- There is no command-line entry point yet. The Gradio app (`app.py`) still runs the older typography engine.

## Older typography engine (`cli.py`, `app.py`, `glyphforge/typography`)

- Raster output only: PNG, no vector export.
- Text is axis-aligned: no rotation and no curved baselines.
- Long words or phrases reduce packing efficiency and can lower density.
- Fallback segmentation (without rembg) can underperform on cluttered backgrounds. Tuning: a smaller font range, a different density, or more placement attempts.

## Frozen baseline (`glyphforge/baselines/lanes`)

- It is a comparator. Its recorded numbers describe that engine, not a target.
- Its PNG is rasterised with resvg, the same renderer as the engine. Older outputs recorded `rasterizer: pillow_fallback` (the Pillow fallback was removed in T0). The evaluation scores the SVG, so the committed evaluation numbers do not change.
- Since T0b it sets text in the bundled font. `data/eval/results/lanes_baseline.json` was measured earlier with system DejaVu Sans, so those lane numbers do not describe the current comparator until they are measured again.
- Rendering loads only the bundled fonts. Text that names any other family, or none, is an error.

## Dependencies

- `scipy` is needed only by the quarantined code (`legacy` extra).
- `torch` is optional (`gpu` extra). The older typography engine uses it for GPU reporting only.
