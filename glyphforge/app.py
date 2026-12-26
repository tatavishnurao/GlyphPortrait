"""The web page. It calls the same ``render`` function as the command line; only ``build_app`` needs gradio."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from glyphforge.canvas.fit import load_presets
from glyphforge.lanes.regions import MODES
from glyphforge.pipeline import COLORS, DESIGNS, RenderOptions
from glyphforge.render import USER_ERRORS, InputError, make_options, render
from glyphforge.textfit.hero import NAME_POSITIONS


def generate(
    photo_path: str | None,
    text: str,
    canvas: str = "4x5",
    name: str = "",
    mode: str = "both",
    color: str = "mono",
    name_position: str = "lower",
    design: str = "named",
    outline: bool = False,
) -> tuple[str, str, str]:
    """Render into a new temporary folder. Returns the SVG path, the PNG path and any notes."""
    if not photo_path:
        raise InputError("no photo given")
    options = make_options(
        name=name or "", mode=mode, color=color, name_position=name_position, design=design, outline=outline
    )
    folder = Path(tempfile.mkdtemp(prefix="glyphportrait-"))
    try:
        result = render(Path(photo_path), text or "", folder / "portrait.svg", canvas=canvas, options=options, png=True)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return str(result.svg_path), str(result.png_path), "\n".join(result.report["notes"])


def build_app() -> Any:
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # gradio reads this when it is imported
    import gradio as gr

    default = RenderOptions()

    def on_click(*values: Any) -> tuple[str, str, str, str]:
        try:
            svg, png, notes = generate(*values)
        except USER_ERRORS as exc:
            raise gr.Error(str(exc)) from exc
        return png, svg, png, notes

    with gr.Blocks(title="GlyphPortrait", analytics_enabled=False) as page:
        gr.Markdown("# GlyphPortrait\nA photo of one person and some words become a portrait made of those words.")
        with gr.Row():
            with gr.Column():
                # image_mode=None passes the uploaded file on as it is, so the result matches the command line.
                photo = gr.Image(label="Photo", type="filepath", image_mode=None, sources=["upload"])
                text = gr.Textbox(label="Words or story", lines=6)
                name = gr.Textbox(label="Name (optional)")
                canvas = gr.Dropdown(
                    list(load_presets()),
                    value="4x5",
                    label="Canvas, or WIDTHxHEIGHT in pixels",
                    allow_custom_value=True,
                )
                mode = gr.Radio(list(MODES), value=default.mode, label="Fill")
                color = gr.Radio(list(COLORS), value=default.color, label="Color")
                name_position = gr.Radio(list(NAME_POSITIONS), value=default.name_position, label="Name position")
                design = gr.Radio(list(DESIGNS), value=default.design, label="Design")
                outline = gr.Checkbox(value=default.outline, label="Brighter edge (rows design only)")
                button = gr.Button("Make the portrait", variant="primary")
            with gr.Column():
                preview = gr.Image(label="Portrait", type="filepath")
                svg_file = gr.File(label="SVG")
                png_file = gr.File(label="PNG")
                notes = gr.Textbox(label="Notes", interactive=False)
        inputs = [photo, text, canvas, name, mode, color, name_position, design, outline]
        button.click(on_click, inputs, [preview, svg_file, png_file, notes])
    return page
