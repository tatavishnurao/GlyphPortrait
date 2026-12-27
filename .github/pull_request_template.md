## Summary
- What changed?
- Why this change?

## Scope
- In scope:
- Out of scope:

## Implementation Notes
- Key design decisions:
- Tradeoffs:

## Validation
- [ ] Unit tests
- [ ] Integration/smoke checks
- [ ] Golden outputs unchanged, or the change explained (if the drawing changed)
- [ ] CLI path verified (if CLI touched)
- [ ] Gradio path verified (if UI touched)

Commands run:
```bash
pytest -q
ruff check .
glyph render data/eval/images/frederick_douglass.jpg --text data/eval/words.txt --name "Frederick Douglass" --png -o out.svg
```

## Visual Evidence (for rendering/layout PRs)
- Before:
- After:
- Sample outputs:

## Risks
- Potential regressions:
- Mitigations:

## Docs
- [ ] README updated (if needed)
- [ ] `docs/architecture/README.md` updated (if a stage changed)
- [ ] `docs/evaluation.md` updated, failures included (if the default render changed)
- [ ] `docs/limitations.md` updated (if constraints changed)

## Checklist
- [ ] No photo without a source, licence and hash in its manifest
- [ ] Python-first, local-first workflow preserved
- [ ] Code formatted and readable
- [ ] Tests pass locally
