"""Build the report page.

python -m glyphforge.report --engine ENGINE.json --control CONTROL.json [--readability R.json] [--renders DIR] --out report.html

Give --engine and --control once per comparison. --readability and --renders are optional; when given, there must
be one per comparison, in the same order. A render is read from DIR/<photo id>/portrait.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from glyphforge.gate.freeze import ROOT
from glyphforge.report.data import load_comparison
from glyphforge.report.page import build_page


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m glyphforge.report", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--engine", type=Path, action="append", required=True)
    parser.add_argument("--control", type=Path, action="append", required=True)
    parser.add_argument("--readability", type=Path, action="append", default=[])
    parser.add_argument("--renders", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        n = len(args.engine)
        if len(args.control) != n or len(args.readability) not in (0, n) or len(args.renders) not in (0, n):
            raise ValueError("give one --control per --engine; --readability and --renders: none, or one per --engine")
        nothing = [None] * n
        inputs = zip(args.engine, args.control, args.readability or nothing, args.renders or nothing)
        page = build_page([load_comparison(*paths, root=root) for paths in inputs])
        args.out.write_text(page, encoding="utf-8")
    except KeyError as exc:
        print(f"error: an input file has no field {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:  # bad JSON is a ValueError too
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
