"""Command line: ``glyph render photo.jpg --text story.txt --canvas 4x5 --mode both -o out.svg``.

``glyph setup`` downloads the models that ``render`` needs. ``glyph render`` never uses the network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from glyphforge.canvas.fit import load_presets
from glyphforge.lanes.regions import MODES
from glyphforge.models import MODELS, ModelUnavailable, model_path
from glyphforge.pipeline import COLORS, DESIGNS, RenderOptions
from glyphforge.render import USER_ERRORS, InputError, make_options, render
from glyphforge.textfit.hero import NAME_POSITIONS

RENDER_MODELS = ("yunet", "pphumanseg")  # face detection and the person mask; the others are for evaluation only


def build_parser() -> argparse.ArgumentParser:
    default = RenderOptions()
    parser = argparse.ArgumentParser(
        prog="glyph", description="Turn a photo of a person into a portrait made of words."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="download the models that render needs (once)")
    setup.add_argument("--all", action="store_true", help="also the models of the evaluation and the tests (70 MB)")
    cmd = commands.add_parser("render", help="photo + text file -> SVG (and PNG)")
    cmd.add_argument("photo", type=Path, help="photo of one person")
    cmd.add_argument(
        "--text", type=Path, required=True, metavar="FILE", help="words (comma or line separated), a story, or both"
    )
    cmd.add_argument(
        "--canvas", default="4x5", help=f"{', '.join(load_presets())} or WIDTHxHEIGHT in pixels (default: 4x5)"
    )
    cmd.add_argument("--name", default=default.name, help="name drawn once, large, on the body")
    cmd.add_argument(
        "--design",
        choices=DESIGNS,
        default=default.design,
        help="named: large name and keywords; plain: small words only; rows: straight rows, large name and keywords",
    )
    cmd.add_argument("--outline", action="store_true", help="with --design rows: brighter letters along the edge")
    cmd.add_argument("--mode", choices=MODES, default=default.mode, help="part of the person to fill with words")
    cmd.add_argument("--color", choices=COLORS, default=default.color, help="text colour")
    cmd.add_argument("--name-position", choices=NAME_POSITIONS, default=default.name_position)
    cmd.add_argument("--png", action="store_true", help="also write a PNG next to the SVG")
    cmd.add_argument("-o", "--output", type=Path, help="output .svg file (default: PHOTO-portrait.svg in this folder)")
    return parser


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")  # Windows editors may add a byte order mark
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read the text file {path}: {exc}") from exc


def _setup(everything: bool) -> None:
    """Fetch each model unless a verified copy is already there."""
    for name in MODELS if everything else RENDER_MODELS:
        try:
            path = model_path(name)
        except OSError as exc:
            raise ModelUnavailable(f"cannot save model {name!r}: {exc}") from exc
        print(f"{path.name}  {path.stat().st_size / 1e6:.1f} MB  {MODELS[name].license}  {path}")


def _render(args: argparse.Namespace) -> None:
    options = make_options(
        name=args.name,
        design=args.design,
        outline=args.outline,
        mode=args.mode,
        color=args.color,
        name_position=args.name_position,
    )
    output = args.output or Path(f"{args.photo.stem}-portrait.svg")  # its PNG can never have the photo's own name
    result = render(args.photo, _read_text(args.text), output, canvas=args.canvas, options=options, png=args.png)
    for note in result.report["notes"]:
        print("note:", note, file=sys.stderr)
    for path in (result.svg_path, result.png_path):
        if path is not None:
            print(path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "setup":
            _setup(args.all)
        else:
            _render(args)
    except USER_ERRORS as exc:
        print("error:", " ".join(str(exc).split()), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
