# Limitations

## Picture

- **The default design fails its own test** against straight rows of the same words: it is worse on face brightness, and it misses the limit
  for reading by OCR at 4x by a very small amount (0.9867 against 0.9869).
  Numbers: [evaluation.md](evaluation.md).
- **Straight rows of the same fineness (230) are closer to the photo** than this engine on every deciding picture
  metric. The engine is easier to read there, and looks different. The test uses coarser rows (100).
- Detail smaller than a line of text is lost: at 230 lines on the long side, eyes in a small face are a few words wide.
  Portraits with a large, evenly lit face work best.
- 9 to 18% of the face has no text near it, mostly at the ends of lines and where lines meet. It looks like dark specks.
- Dark clothing is drawn very dark. A part of the words there cannot be seen at normal size.
- Small words are meant for zooming in or for print. At normal size OCR reads 0.1% of all words, against 74% in the
  straight rows of the test. Only the name and the large keywords are machine-readable there, when located.
- Lines may run up to 2 px outside the person's outline.
- A tall canvas such as `9x16` leaves the top of the picture empty when the photo is wider: the person stands at the
  bottom edge.

## Photo

- One person, with the whole face in the picture. The render stops with an error when it finds no face, a second face
  of similar size, a face cut off by the edge, a face narrower than 6% of the short side, or a photo without contrast.
- If a helmet, picture or pattern next to the person is mistaken for a face, it is hidden first. That can change the
  drawing slightly.
- If no good outline of the person is found, the render stops with an error. It never draws with a bad outline.
- `glyph setup` must have run once. Without the face model the render stops; without the person model it uses a
  simpler outline method and says so.

## Text

- Characters that the bundled font does not have are left out, with a note. The font covers
  Latin letters. Greek (except Δ, Ω, μ and π), Cyrillic, Arabic, Indian and East Asian scripts and emoji are missing.
- Text is drawn in capitals.
- A line with a phrase of more than five words is read as a story: short words such as "the" are not drawn.

## Web page

- Each portrait leaves about 4 MB in the system's temporary folder (`glyphportrait-*` and `gradio`).

## Measurement

- **The recorded scores cannot be fully reproduced.** They cover 15 or 16 evaluation photos (4 for
  `--design rows`, 3 of them removed) and 14 or 16 holdout photos. This repository now has 8 evaluation photos and 11 holdout photos. The scores are kept as they were recorded,
  as historical results.
- **The exact drawing depends on the type of CPU.** OpenCV uses different code on different processors. The same photo and
  words can then give a drawing that differs by a word or two, also with the same package versions. On one computer the
  result is always the same. The 16 tests that compare exact results (marker `cpu_exact`) are skipped on hosted CI
  runners and must be run on a local machine.
- The evaluation photos were used for tuning. The holdout was not run for the current default, because it already fails on
  them, and there is no sealed evaluation.
- Results move when the word list starts at another word: the mean face error changes by 0.1 to 0.5 for the same photos.
- OCR at 4x reads about 99% of the words in both arms, so it hardly tells them apart. One word more or less in 4,500
  can decide that condition.
- OCR checks each word at its known place, straightened and with its contrast stretched. It shows that a word can be
  read, not that a person finds it, and it cannot detect a word that is too dim.

## Other code in this repository

- `cli.py` and `glyphforge/typography`: the older engine. PNG only, straight text.
- `glyphforge/baselines`: the comparison engines. `data/eval/results/lanes_baseline.json` was measured before that
  engine used the bundled font, so it does not describe the current code.
