# Photo set decisions

Dated log of changes to the tracked photo sets. Add a new entry; do not edit old ones.

## 2026-12-10: tracked sets hold cleared photos only

Licences were checked on 2026-12-10 against each Commons file page by an automated fetch. The page text
was read in summary form for some files, so "cleared" means that check, not a legal review.

| Photo | From | Decision | Reason |
|---|---|---|---|
| michelle_obama | data/eval | Removed from the tracked set; kept in the local extended set | The page limits use to news and personal printing and bars manipulation. This conflicts with a plain public-domain reading. |
| pearl_bailey | data/holdout | Removed from the tracked set; kept in the local extended set | Public domain per the Library of Congress, but the estate asks for no cropping or colorizing, and for credit. |
| franz_lehar | data/holdout | Removed from the tracked set; kept in the local extended set | Public domain in the United States only; author unknown. |
| mona_lisa, pearl_earring, migrant_mother | data/eval | Stay tracked, marked `pending_owner_check` | The licence text was not read verbatim. The owner checks these pages. |

Consequences:

- The tracked sets are now 15 evaluation and 14 holdout photos.
- The holdout was frozen on 2026-10-19. The two holdout removals happen after its results were read.
  The reason is licensing, not scores, but the 16-image holdout numbers no longer describe the set.
- `docs/evaluation.md`, `data/*/results/` and the thresholds file still describe the 16-image sets.
  They are historical records and are not edited. A new dated freeze on the final set replaces them.
- The removed photos remain in git history. History is not rewritten.
- The local extended set is `local/eval/` (git-ignored); `scripts/evaluate.py --set local` reads it.
- `docs/gallery/contact_sheet.jpg` was regenerated without michelle_obama.
  The franz_lehar panels were cut from `docs/gallery/wash_comparison_holdout.jpg`.

## 2026-12-10: how the sets are reproduced (D6)

Tracked photos plus the sha256 in each manifest are the source of truth.
`python scripts/verify_data.py` checks them without a network connection.

## 2026-12-10: sealed set for the photos still to be added

The owner will add four photos (profile and three-quarter poses). They go in `data/sealed/`, not in
the evaluation or holdout sets.

- Baselines (plain halftone, masked halftone, lanes) may run on them at any time.
- Nothing is tuned on them: no engine, metric, threshold or preset decision may use their results.
- The engine is scored on them only at T13. `scripts/evaluate.py` refuses `--engine streamlines
  --set sealed` without `--final-report`. This guard covers the harness only; calling the engine
  directly on these files is also not allowed before T13.
- Each photo needs a recorded source URL and licence before it is added.

## 2026-12-10: the gate scores the engine without the wash

- The gate scores the streamline engine with the wash off.
- The washed render contains a blurred image of the source photo. It is reported separately, labelled
  `source-derived`, and takes no part in the gate.
- `scripts/evaluate.py --wash` is optional and off by default.
- The halftones get no wash.
- The engine's own default (`RenderOptions.wash`) is not changed by this decision.

## 2026-12-10: win rule, written before the T3 run

The engine is compared with the masked halftone: same photo, words, canvas and subject mask.

The engine passes only if all of these hold on the holdout set:

1. Face MAE (`target_face_mae`, lower is better): better mean, and better on a majority of photos.
2. Edge overlap (`target_edge`): better mean, and better on a majority of photos.
3. Blur-compare (`target_blur_r`): better mean, and better on a majority of photos.
4. Legibility floor: mean OCR word recovery at 4x zoom (`ocr_word_recovery_z4`) is not lower than the
   masked halftone's. This comes from the project plan ("at equal OCR legibility"). Without it, smaller
   text could win the other three.

Details:

- A majority is more than half of all photos in the set. A tie is not a win.
- A photo that cannot be scored for either arm is not a win and is left out of both means.
- If the engine cannot be scored on a photo where the masked halftone can, the engine fails.
- SSIM (`target_ssim`) is reported. It cannot pass or fail the engine.
- The evaluation set is the tuning set. It is reported in the same form and does not decide the gate.
- The plain halftone, OCR at 1x and OCR inside the face are reported only.

## Amendment (2026-12-25): name and top keywords readable at 1x

Added **after** the CP1 holdout result was seen (commit a1b47f8: OCR word recovery at 1x was 0.000).
The win rule above is unchanged. This is an extra condition on later engine work, not a re-reading of CP1.

The engine must, on a majority of the evaluation photos (more than half; 8 of 15):

- have every word of the photo's name, and each of the top 3 keywords, read exactly, at least once, by
  the gate's recognizer at 1x on the 1400 px scoring canvas.

Details:

- Names are listed in `data/eval/names.json`. The top 3 keywords are the first three in
  `data/eval/words.txt` that are not words of the name.
- A photo that is not rendered or cannot be scored does not count as readable.
- Body text may stay zoom-only.
- The frozen rule still applies on the evaluation set, including "same photo, words, canvas and mask":
  when the engine's words include the name, the masked halftone is run again with the same words. The
  frozen result files are not changed.
- Code: `glyphforge/gate/amendment.py`.

Also from this date: every holdout run is logged in `data/holdout/RUNLOG.txt`, and there are no more
holdout runs until CP3.

## Second amendment (2026-12-25): the name in one piece, on the body

Both this amendment and the one before it were written **after** the CP1 holdout result was seen. The win rule
is unchanged. This entry replaces the name condition of the first amendment, which one stray copy of each word
could meet. It was written before any T10 code or result.

A photo is readable only if both hold, at 1x on the 1400 px scoring canvas:

1. **Name.** At least one placement has all the words of the name, in order, next to each other on one lane, and
   the gate's recognizer reads every one of them exactly. That placement is on the subject (its centre line is
   inside the scoring mask along its whole length), below the face (its top is under the bottom of the detected
   face box) and fully on screen. Its height is taken as one em, centred on the lane. If too little body is
   visible for this, or no face is found, the photo is not readable.
2. **Top 3 keywords.** Each is read exactly at least once, anywhere.

Pass: more than half of the evaluation photos (8 of 15). A photo without a result is not readable.
Code: `glyphforge/gate/amendment.py`; per-photo table: `python scripts/readability.py --tag <tag>`.

## 2026-12-25: names for the holdout photos

`data/holdout/names.json` holds the name each holdout photo is rendered with, committed with its hash
(`names.sha256`) before any holdout run that uses names. Names come from the manifest's Commons titles only; nobody
was identified from a face. `na_921_7169` and `na_932_7106` have archive numbers and no named person, so their entry
is null: they are rendered without a name and cannot count as readable under the second amendment. Photos, manifest
and metrics are unchanged.

## 2026-12-25: new freeze with text centred on its lane

resvg ignored the baseline attribute on the text group, so the engine's body text and both halftone controls were
drawn 0.35 em above their lanes, while the OCR crop and the subject mask assume centred text. The owner approved
changing the frozen control for this fix only. The win rule, thresholds, metrics and photos are unchanged. The
2026-12-10 freeze stays on record; all its scores were measured with the defect in both arms.

`glyphforge/gate/freeze-2026-12-25.json` covers the evaluation set. The gated comparison is the default render with
names against the masked halftone with the same words, plus the 1x readability rule. The holdout is not run here.

## 2026-12-25: name position and ungated styles

- The default keeps the name under the head and shoulders, just outside the area the gate scores. It was placed there
  because an upper-chest version won 0 of 15 evaluation photos on edge overlap. `--name-position chest` draws the
  name right under the face; it is not gated.
- Outline only, body only and photo colour are styles, not gated renders. They must pass the leakage and SVG tests.
  Results from them carry `"gated": false`.
- Outline lanes have a minimum brightness (tone 0.25), picked by eye, so the silhouette shows on dark clothing.

## 2026-12-25: placeholder for the two unnamed holdout photos

Decided by the owner, before any holdout run with names: `na_921_7169` and `na_932_7106` are both rendered with the
fixed placeholder "Unknown Sitter". This replaces the null entries described above, with a new hash in
`names.sha256`. Every report that uses the holdout must say that these two names are placeholders.

## 2026-12-25: the CP1 holdout pass is superseded

The CP1 engine (commit a1b47f8, scored against the control frozen on 2026-12-10) passed the win rule on the holdout, but both arms were drawn with
the text 0.35 em too high. The halftone lost more from this than the engine did: on the evaluation set its face MAE went
from 15.042 to 13.422 once the text was centred, against 13.290 to 13.185 for the CP1 engine. The pass is therefore
**superseded** and must not be quoted as a result. The 2026-12-10 freeze and all result files stay as a record. There is no valid
holdout result until the run at CP3.

## 2026-12-25: tuning round, at most three attempts

Allowed by the owner. Evaluation set only; win rule, metrics and halftone control frozen; no per-photo settings. An
attempt passes only if the default render, with names, meets the win rule and the readability rule. Every attempt is
listed, passed or not. Face MAE moves by about 0.1 to 0.2 on the mean when only the starting word changes, so a pass
by less than that is not evidence of a better engine.

**Attempt 1: no outline minimum in the default.** Hypothesis: the brighter outline flattens the face. This is the
owner's first candidate. It was already run as step D of the diagnosis, before this hypothesis was written; it is
counted as an attempt all the same. Result: **FAIL**, face MAE 13.716 v 13.380 (8 of 15), edge 0.810 v 0.790 (9),
blur 0.966 v 0.959 (13), OCR 4x 0.9869 v 0.9869. Without any minimum the face cannot be brightened by it, so keeping
it off the face only would not do better on the face. The minimum stays.

**Attempt 2: no outline band inside the face box.** Hypothesis: on the photos that lose, the band covers 7 to 15% of
the face box, and its lanes follow the silhouette instead of the shading there. Single change: in the default mode the
part of the band inside the detected face box belongs to the body region, so lanes there are traced as in the CP1
engine, and the outline minimum does not apply there. Outline-only mode keeps its full outline. Expected: face MAE falls
by about 0.5 on the mean, mostly on the 7 losing photos.

Result of attempt 2: **FAIL**, face MAE 13.741 v 13.380 (8 of 15), edge 0.812 v 0.790 (9), blur 0.965 v 0.959 (12),
OCR 4x 0.9876 v 0.9869, readable 15 of 15. Better than the default before it (14.050), and on 6 of the 7 losing photos.

**Attempt 3: text reaches the end of its lane.** Based on attempt 2. Measured on its renders: 9 to 18% of the face has no
text near it, against 0 to 3% in the halftone, and on all 15 photos the render is too dark there. About 5% of the face
is lane without a word: after the last word that fits, a lane ends with one lane spacing of black on average, and where
lanes meet head-on these ends join into dark strips. Hypothesis: these gaps cause a part of the face error. Single
change: when no further word fits, the letters of that lane are enlarged, by at most 25%, so the text ends at the end
of the lane. 25% is set by geometry, not by scores: capitals are 0.7 em high and text is at most 1.10 lane spacings,
so they stay under one spacing (0.96). It applies to every body lane on every photo. Expected: a lower face MAE on most
photos, not only on the 7.

Result of attempt 3: **FAIL**, face MAE 12.162 v 13.380 (9 of 15), edge 0.836 v 0.790 (11), blur 0.971 v 0.959 (13),
readable 15 of 15, but OCR 4x **0.4018** v 0.9869. Cause, found afterwards without scoring: letters were sized in 1/8 px
steps while the layout and the OCR crop measure widths in 1/4 px steps, so words are not drawn where the layout puts
them. The picture scores stand for the picture that was drawn; the lanes also end up to 2% past or before their end.

All three attempts failed, so tuning stopped. The code of attempts 2 and 3 is on branch `exec/tuning-attempt-3` and is
not merged; the default render is the one scored in the 2026-12-25 freeze, and it fails the gate.

## 2026-12-26: attempt 3 repaired and scored once more, in five word orders

Approved by the owner after the three attempts had failed. This is a **fourth scored run** and is reported as one.
Written before the run.

- **Repair:** letters stretched to reach the lane end are sized in steps of 1/4 px, the step in which the layout and
  the OCR crop measure letter widths. It was 1/8 px. Nothing else in attempt 3 changes (attempt 2 is part of it).
- **Orders:** the 30 words of `data/eval/words.txt`, starting at word 0, 5, 10, 15 and 20 (the words before the start
  move to the end). Engine and halftone get the same text in each order, with the photo's name, on the 15 evaluation
  photos. The engine draws the first three words large, so those differ between orders as well.
- **It becomes the default only if** the normal order (0) passes both the win rule and the readability rule, **and** at
  least 4 of the 5 orders pass the win rule. Missing only the OCR 4x floor is a fail. This is stricter than the frozen
  rule, which does not change.
- **Reporting only:** the CP1 engine without names, against the halftone without names, in the same five orders.
- All results are published. Tuning ends here whatever the result: on a pass a new dated freeze is made; on a fail the
  default before tuning ships, reported as failing the gate, with the CP1 no-name version as an option.

**Result: FAIL.** The normal order misses the OCR floor (0.9862 v 0.9869) and 2 of 5 orders pass the win rule (10 and
15). The picture metrics win in all five orders; readable 15 of 15. The default does not change. Attempt 3 stays on
branch `exec/tuning-attempt-3-repaired`. Reported only: the CP1 engine passes in 3 of 5 orders (0, 5, 10).

**The plain option.** The CP1 design without large words is offered as `--design plain`. It is not gated. It is not
byte-identical to CP1: the current code also turns lines that run from right to left, so no text is upside down. Its own
result, without names: face MAE 13.220 v 13.422 (9 of 15), pass in the normal order, pass in 3 of 5 orders (0, 5, 20).
It does not meet the 1x readability rule, because it has no large words.

## 2026-12-26: gallery and credits

`docs/gallery/contact_sheet.jpg` now shows the current default on the 11 cleared evaluation photos. The three photos
with status `pending_owner_check` and the owner's own photo are no longer in it. Photo credits are in `data/README.md`.

## 2026-12-26: findings of the leakage audit

- **The control does not isolate the field.** It has 100 rows, the engine 230 lines. With 230 rows the control beats the
  engine on all three picture metrics (face MAE 9.218 v 14.050) and loses on OCR 4x (0.9444 v 0.9867). Reported in the
  README; the frozen control and rule are unchanged.
- **Scope of the holdout log.** It covers `scripts/evaluate.py`. `scripts/mask_iou.py` and three test files also read
  holdout photos (masks and halftones, no engine scores) and are not logged.
- **`evaluate.py --only` runs are no longer labelled gated**, and neither is the repaired attempt 3.

## 2026-12-26: findings of the test audit

25 bugs were planted; 14 were not noticed in the test folders that were run. Eleven of them now have a test
(`tests/t14_audit`, `tests/t13_report`), and each test was seen to fail with its bug. Not covered: an unscaled face
centre on large photos and a view box rounded by less than a pixel (no visible effect found), and a mask step that only
the older engines use. Also fixed: `--design plain --mode outline` gives one error line, and `--rescore` refuses options
other than those of the render.

## 2026-12-26: v1 closed

Decided by the owner.

- **The holdout was not run for the current default**, because it already fails on the evaluation set. This replaces the
  run planned for CP3, which is still mentioned in earlier entries, in `freeze-2026-12-25.json` and in `refreeze.py`.
- **No sealed evaluation:** only a manifest exists, and the engine was never run on it.
- v1 ships with the default reported as failing the gate, and `--design plain` as an ungated option.

## 2026-12-26: the engine at 100 lines is rejected

Decided by the owner after a look at four photos: readable text, but the faces break (face MAE 32.9 against 17.2 for
the default). `explore/100-lines` stays unmerged. Numbers: docs/evaluation.md.

A product style `--design rows` was asked for next: straight rows with a large name and keywords. It is not a gate
attempt, and no result of it counts for the gate.

## 2026-12-26: rows is an option, not the default

Decided by the owner: `--design rows` is merged as an option. The default stays `named`, and `--outline` stays off
unless asked for. The README states the trade-off: the default shows the face but its text needs zoom; rows is readable
but loses facial detail.

## 2026-12-26: four more photos removed, and the history cleaned

Decided by the owner. migrant_mother, mona_lisa and pearl_earring leave the evaluation set because no person has checked
their licence text; the owner withdraws the photo `vishnu`. The evaluation set is now 11 photos.

- **Old scores are historical.** Every result in `data/eval/results/` and `docs/evaluation.md` that covers 15 or 16 photos
  stays as it was recorded. It cannot be reproduced from the public set, and no score was recomputed for the 11 photos.
- The frozen files are unchanged. `eval/manifest.json` keeps the id and hash of each removed photo under
  `removed_images`, and `gate/freeze.py` reads them, so the frozen photo hash can still be checked.
- The golden hashes and the replay record lost the rows of the four photos; the other rows are unchanged. The golden test
  of the old lane engine used `vishnu`; it now uses `marie_curie`, recorded with the same unchanged engine.
- This replaces "History is not rewritten" of 2026-12-10. The whole history was rewritten. Removed from every commit: all
  seven removed photos, the gallery pictures that showed them, renders made from another photo of the owner, the
  Digital Micrography paper, and the Jordan and Goku studies with their images, code, notes and data. Two general code
  files that began in the Goku study stay under `legacy/` (`recipes/word_tribute.py`, `micrography/flow_layout.py`).
  Earlier commits can
  therefore refer to files they no longer hold, and their tests may not pass.
- The author's email address in the commits became the GitHub no-reply address. Nothing else about the commits changed.
- `docs/evaluation.md` and this log cite the new commit ids. Commit messages and some recorded results in
  `data/eval/results/` still cite the old ones:

| Old | New |
|---|---|
| 616f892 | b9e9a35 |
| bd431d2 | eac58bf |
| d4e7022 | 68d34b5 |
| 865c2cd | a1b47f8 |
| d603fbc | 504ed85 |
| b9dc45c | 8d20534 |
| b055e7c | 20b9c1b |
| a29303e | 665bd14 |
| 5801d28 | ba6b3d2 |
| ff2399e | 5312721 |
| ca86e01 | e377dab |
| dbdd2f1 | 7de8d88 |

`7c16114` was a tuning attempt that was not merged; it is not in this history. The branches `exec/tuning-attempt-3`,
`exec/tuning-attempt-3-repaired` and `explore/100-lines` are local and are not published.

## 2026-12-27: six more photos removed

Decided by the owner, before publication. The evaluation set is now 8 photos and the holdout 11.

| Photo | From | Reason |
|---|---|---|
| barack_obama | data/eval | The White House page of the photo limits its use to news and personal printing and bars manipulation. michelle_obama was removed for the same reason. |
| albert_einstein | data/eval | Wikimedia Commons says that it cannot have been published before 2001. It can therefore still be under copyright in the United States. |
| marie_curie | data/eval | A Paris library that holds the photo reserves its reproduction for private use, and no publication before 1931 was found. The Smithsonian states no known restrictions. |
| clementis | data/holdout | The archive names the news agency CTK as the photographer and does not say CC0, as was recorded here. |
| na_921_7169 | data/holdout | A record sleeve of 1968 fills much of the foreground. The CC0 of the photo does not say that it covers the sleeve. |
| samantha_cristoforetti | data/holdout | The NASA Johnson page on Flickr says CC BY-NC 2.0. |

These are doubts, not legal findings. The sources of the other 19 photos were read too, and no such restriction was found.

- All six are removed from every commit, together with the gallery pictures that showed them. The new contact sheet is made
  from the same saved renders and shows the 8 remaining photos. The picture in the README is now `frederick_douglass`:
  one normal render, without scoring or tuning. The commit ids in the table above are the ones after this change.
- **No recorded score changed.** All result files are as they were, and they also hold the scores of the removed photos.
  The original sets cannot be fully reproduced from this repository. `removed_images` in both manifests keeps the id and
  hash of each photo that was in a freeze, so the frozen photo hashes can still be checked. The replay record keeps its
  rows; the test uses the rows of the 8 photos. `holdout/names.json` is fixed by its hash and keeps all 14 names.
- **One golden hash was recorded:** the old lane engine on `frederick_douglass`, in place of `marie_curie`. The engine did
  not change. No other golden value changed; the rows of removed photos were deleted.
- `na_932_7106` stays in the holdout. It shows a bust by Pieter de Monchy; the credit is in `assets/SOURCES.md`.
- The 16 tests that compare exact results (`cpu_exact`) are skipped on hosted CI runners, because the drawing depends on
  the type of CPU. Nothing was recorded again for them.
