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
