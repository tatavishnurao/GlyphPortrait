# GlyphForge Architecture

> This page describes the first version of this repository; the studies, experiments and examples of that version were removed. For the current engine see [How it works](architecture/README.md).

## Repository Roles

- `glyphforge/`
  Reusable core engine for portrait preprocessing, mask handling, typography
  layout, and generic rendering.
- `scripts/`
  Thin wrappers for local execution of workflows.

## Core Engine Pipeline (`glyphforge/`)

1. Input portrait loaded via Gradio/CLI.
2. Preprocessing resizes and crops to target output ratio.
3. Segmentation attempts:
   - `rembg` (when available)
   - OpenCV GrabCut fallback
   - Otsu threshold fallback
4. Mask cleanup with morphology + blur thresholding.
5. Keyword parser converts text to weighted words.
6. Layout engine places words with:
   - priority by weight
   - grayscale/edge-guided importance sampling
   - deterministic seed behavior
   - bbox-in-mask and occupancy-grid collision checks
7. Renderer applies theme-aware text coloring.
8. Export writes high-resolution PNG.

## Design Intent

- Keep `glyphforge/` small and reusable.
