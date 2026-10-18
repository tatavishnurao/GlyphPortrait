# Bundled fonts

`GlyphPortraitBarlow-*.ttf` are Barlow Condensed (Copyright 2017 The Barlow
Project Authors, SIL Open Font License 1.1, see `OFL.txt`), modified by
`scripts/build_fonts.py`: kerning (GPOS, kern) and substitutions (GSUB) are
removed and the family is renamed "GlyphPortrait Barlow". The modification
makes every renderer advance glyphs by identical widths, so text laid out by
the engine lands exactly where the SVG renderer draws it.
