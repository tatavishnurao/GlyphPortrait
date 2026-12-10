"""Command line for the freeze. See freeze.py."""

from __future__ import annotations

import argparse

from glyphforge.gate.freeze import build_freeze, load_freeze, write_freeze


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m glyphforge.gate")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", metavar="DATE", help="write a new freeze from data/*/results")
    group.add_argument("--check", metavar="DATE", help="verify a freeze and recompute it from its results")
    args = parser.parse_args()
    if args.freeze:
        freeze = build_freeze(args.freeze)
        print(f"sha256 {write_freeze(freeze)}")
    else:
        freeze = load_freeze(args.check)
        if build_freeze(args.check) != freeze:
            raise SystemExit("the results, manifests or words no longer produce this freeze")
        print("freeze verified")
    print(f"engine passes the gate: {freeze['passed']}")


if __name__ == "__main__":
    main()
