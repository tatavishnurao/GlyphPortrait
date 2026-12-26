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

## Credits

The MIT licence of this repository covers the code. It does not cover the photos or the fonts
(`glyphforge/assets/fonts`, SIL Open Font License).

Evaluation photos, as stated in `eval/manifest.json`. The licence is what Wikimedia Commons states for the file;
`pending_owner_check` means that the licence text has not been checked by a person yet.

| Photo | Licence | Status | Source | Author |
|---|---|---|---|---|
| astronaut_collins | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Commander_Eileen_Collins_-_GPN-2000-001177.jpg> | Robert Markowitz |
| mae_jemison | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Mae_Carol_Jemison.jpg> | NASA |
| guion_bluford | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Guion_Bluford.jpg> | NASA; retouched by Cofeeandcrumbs |
| kalpana_chawla | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Kalpana_Chawla,_NASA_photo_portrait_in_orange_suit.jpg> | NASA |
| barack_obama | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg> | Official White House Photo by Pete Souza |
| abraham_lincoln | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg> | Alexander Gardner |
| frederick_douglass | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Frederick_Douglass_(circa_1879).jpg> | George Kendall Warren |
| albert_einstein | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Einstein_1921_by_F_Schmutzer_-_restoration.jpg> | Ferdinand Schmutzer / Adam Cuerden |
| marie_curie | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Marie_Curie_c._1920s.jpg> | Henri Manuel |
| harriet_tubman | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Harriet_Tubman_by_Squyer,_NPG,_c1885.jpg> | Photographer: Horatio Seymour Squyer, 1848 - 18 Dec 1905 |
| migrant_mother | Public domain | pending_owner_check | <https://commons.wikimedia.org/wiki/File:Lange-MigrantMother02.jpg> | Dorothea Lange |
| mona_lisa | Public domain | pending_owner_check | <https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg> | Leonardo da Vinci |
| pearl_earring | Public domain | pending_owner_check | <https://commons.wikimedia.org/wiki/File:1665_Girl_with_a_Pearl_Earring.jpg> | Johannes Vermeer |
| van_gogh | Public domain | cleared | <https://commons.wikimedia.org/wiki/File:Vincent_van_Gogh_-_Self-Portrait_-_Google_Art_Project_(454045).jpg> | Vincent van Gogh |
| vishnu | Own photo, used with permission | owner_photo | the repository owner | Tata Vishnu Rao |

Holdout photos: [assets/SOURCES.md](../assets/SOURCES.md).
