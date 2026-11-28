# Project: beyond-scale-div-coeff

Read the home-level agent index for environment context:
- `~/agents-config/INDEX_RULES.md`
- **Remote fallback:** If `~/agents-config/` is not available locally (e.g., running in a cloud sandbox or on the phone), clone it from `https://github.com/brando90/agents-config.git` or fetch any needed files from `https://raw.githubusercontent.com/brando90/agents-config/main/`.

Read the project-level agent index for project-specific docs:
- `~/beyond-scale-div-coeff/docs/agent-docs/INDEX.md`

## Branch & Experiment Folder Policy (Strongly Prefer `experiments/` Folders Over Branches)

- **Strongly prefer numbered `experiments/` folders straight on `main` over Git branches or pull requests (PRs).** Do not create feature, experiment, or literature-review branches.
- Put every new experiment, analysis, audit, or literature review in its own numbered folder on `main` using `experiments/<NN>_<slug>_start_<DDMonYYYY>/` (add `_end_<DDMonYYYY>` only on archiving; never reuse or overwrite an existing experiment folder).
- Keep each experiment's scripts, configs, `results.md`, plots, and logs colocated inside its folder so `main` stays safe and self-contained without branching.
- Always `git fetch origin` (and `git pull --rebase origin main` if upstream moved), run relevant verification checks (and rebuild both TMLR and DMLR PDFs in the same commit on any semantic `.tex` or `.bib` edit), and push verified work directly to `origin/main`.
- If any external tool or cloud sandbox forces a branch, merge it cleanly into `main`, verify its commit is an ancestor of `origin/main`, and delete the merged branch so only `main` remains on `origin`.
