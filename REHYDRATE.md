# Rehydrating this working copy

On 2026-11-28 the local copy of `rl_resources` was archived to this branch (`wip/2026-11-28-cleanup`) and deleted from the Mac. The branch was cut from `add-ppo-notes` at `674c838eb27e` and holds, in addition to the tracked files, everything that was uncommitted and the git-ignored files that cannot be regenerated (plans, reports, outputs, PDFs, data).

To get the working copy back: clone, `git switch wip/2026-11-28-cleanup`, restore the secrets listed below from `~/dev/_salvage/rl_resources/`, then rebuild what is listed as regenerable.

## Other refs pushed

- `feature/add-madrona-slides` at `f7716553146c` pushed as `wip/2026-11-28-local/feature/add-madrona-slides`

## Git-ignored files NOT committed (public repository)

Copied to `~/dev/_salvage/rl_resources/ignored/` on the Mac instead.

```
         51  .vscode/settings.json
   14309779  downloaded_pdfs/DQN_Muhammed.pdf
     236662  downloaded_pdfs/KakadeLangford-icml2002 (1).pdf
     236662  downloaded_pdfs/KakadeLangford-icml2002.pdf
   73129769  downloaded_pdfs/RLbook2020.pdf
     867643  downloaded_pdfs/lecture_13_advanced_pg.pdf
    8011931  downloaded_pdfs/marl-book.pdf
     281331  downloaded_pdfs/promptengineeringforllms_preview.pdf
    1198815  downloaded_pdfs/rltheorybook_AJKS.pdf
     794143  downloaded_pdfs/sham_thesis.pdf
```

## Regenerable, dropped

Dependency folders, caches, build output and LaTeX by-products (`uv sync`, `npm install`, `mkdocs build`, `latexmk`):

- notebooks/  (11 files, 21.2 MB)
- .Trash-1000/  (2 files, 9.0 MB)
- docs/site/  (54 files, 2.5 MB)
- docs/slides/  (2 files, 0.1 MB)
- docs/theory/  (3 files, 0.0 MB)
- .ruff_cache/  (98 files, 0.0 MB)
- src/  (12 files, 0.0 MB)
- tests/  (5 files, 0.0 MB)
- .DS_Store  (1 files, 0.0 MB)
- docs/  (1 files, 0.0 MB)
- rl_resources.egg-info/  (5 files, 0.0 MB)
- .pytest_cache/  (6 files, 0.0 MB)
