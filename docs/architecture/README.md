# How it works

One function, `glyphforge.render.render`, stands behind the command line and the web page.

```mermaid
flowchart TD
    CLI["glyph render<br/>glyphforge/cli.py"] --> R
    WEB["web page<br/>glyphforge/app.py"] --> R
    R["render()<br/>open photo, check text, crop or pad to the canvas<br/>glyphforge/render.py"] --> P

    subgraph P["render_portrait() - glyphforge/pipeline.py"]
        A["1. face landmarks and person mask, with quality checks<br/>prep/"] --> B["2. tone map: how bright each place must be<br/>tone/"]
        A --> C["3. direction field: which way lines run<br/>field/"]
        W["words: keywords, story, name<br/>words/"] --> D["4. places for the large name and keywords<br/>textfit/hero.py"]
        A --> D
        C --> E["5. evenly spaced lines around the large text<br/>outline band first, then the body - lanes/"]
        D --> E
        E --> F["6. words on lines: size, weight, brightness<br/>textfit/layout.py"]
        B --> F
        F --> G["7. draw it, compare with the tone map, correct<br/>tone/budget.py"]
        G -->|"a few passes"| F
    end

    P --> S["SVG with text on paths, exact output size<br/>svg/write.py"]
    S --> N["PNG, drawn from the SVG with resvg<br/>svg/raster.py"]
```

- **The photo never reaches the output.** It is only measured. The SVG holds text, paths and fonts. The one exception is
  the `wash` option of the Python function: it puts a blurred copy of the photo under the text, is off by default, and
  is labelled as derived from the source.
- `--design plain` skips step 4 and the outline band.
- `--design rows` replaces the flow lines with straight rows (`textfit/rows.py`, a copy of the frozen control's layout) and takes the photo's brightness directly, without correction passes.
- Models (`glyphforge/models.py`) are downloaded by `glyph setup` and checked against a fixed hash. `render()` never
  downloads. The evaluation tools fetch their two extra models on first use.

## Evaluation

```mermaid
flowchart LR
    E["engine"] --> V["scripts/evaluate.py<br/>same photo, words, canvas, mask"]
    H["masked halftone: the same words in straight rows<br/>glyphforge/baselines/halftone.py"] --> V
    V --> J["result files<br/>data/*/results/*.json"]
    J --> K["win rule, written before the T3 run<br/>glyphforge/gate/"]
    J --> Q["report page, from result files only<br/>glyphforge/report/"]
```

The metrics read the finished SVG and the source photo. Nothing in `glyphforge/gate` is imported by the engine.
Results and rules: [../evaluation.md](../evaluation.md).

The drawings `system-overview.svg` and `critical-path.svg` show the earlier lane engine in `glyphforge/baselines/lanes`.
