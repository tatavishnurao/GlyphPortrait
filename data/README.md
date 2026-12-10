# Image sets

- `eval/`: evaluation and tuning photos.
- `holdout/`: held-out photos, not used for tuning.
- `dev/`: manifest only; the images are not tracked.
- `sealed/`: baselines only until the final report; never used for tuning (see DECISIONS.md).
- `DECISIONS.md`: dated log of changes to the sets.

## Manifest fields

Every tracked photo needs a recorded source (`page_url`, or `source` for the owner's own photo),
a `license`, and a `sha256`. Do not add a photo without them.

`licence_status`: `cleared`, `pending_owner_check`, or `owner_photo`.

`appearance` is filled in by hand. `null` means not yet judged.

| Key | Values |
|---|---|
| `pose` | `frontal`, `three_quarter`, `profile` |
| `glasses` | `true`, `false` |
| `dark_skin` | `true`, `false` |
| `hair_heavy` | `true`, `false` |
| `people_count` | integer |
| `body_cropped_at_edge` | `true`, `false` |
| `face_visible` | `true`, `false` |
| `subject_small` | `true`, `false` |
