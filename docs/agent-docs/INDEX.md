# INDEX.md — beyond-scale-div-coeff

Load only the docs relevant to your current task.

## Docs

- [`overview.md`](overview.md) — project purpose, paper link, key API, supported datasets
- [`build-and-dev.md`](build-and-dev.md) — installation, running experiments, batch runners
- [`architecture.md`](architecture.md) — codebase structure: diversity, alignment, training, GINC modules

## Workflow

- Strongly prefer numbered `experiments/<NN>_<slug>_start_<DDMonYYYY>/` folders straight on `main` over Git branches or pull requests (PRs); keep each run's scripts, configs, `results.md`, plots, and logs inside its folder and push verified work straight to `origin/main` (merging and pruning any tool-created branch so only `main` remains).
- Authoritative policy lives in [`AGENTS.md`](../../AGENTS.md), [`CLAUDE.md`](../../CLAUDE.md), [`.cursor/rules/experiments-over-branches.mdc`](../../.cursor/rules/experiments-over-branches.mdc), and `~/agents-config/INDEX_RULES.md`.
