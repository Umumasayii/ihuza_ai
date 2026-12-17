# CLAUDE.md

Instructions for Claude Code when working in this repository.

## Project

Ihuza AI matches Rwandan suppliers with public buyers using past Umucyo tenders. See
[README.md](README.md) for the full overview.

Everything except repository config and `docs/` lives under `src/`:

```
src/
├── ihuza/        the Python package (all code)
├── tests/        pytest suite
├── artifacts/    trained model, metadata and reference database (committed)
├── reports/      results, evaluation write-ups, figures and PDFs
└── data/         raw, processed and runtime data (git-ignored, never committed)
```

- `src/ihuza/`: model and matching logic (load, profiles, rank, evaluate, evidence, db)
- `src/ihuza/api/`: FastAPI service (`uvicorn ihuza.api.main:app`)
- `src/ihuza/dashboard/`: Streamlit front end (`streamlit run src/ihuza/dashboard/streamlit_app.py`)
- `src/ihuza/pipeline/`: data build, training, evaluation and report scripts
  (`python -m ihuza.pipeline.<name>`, after `pip install -e .`)
- Top level: `docs/`, README, Dockerfile, requirements, `pyproject.toml` and tool config
  (`.github/`, `.streamlit/`, `.devcontainer/`, `.claude/`)

Run the tests the same way CI does:

```bash
PYTHONPATH=src python -m pytest -q
```

## Commits

Every commit must be professional and read as the developer's own work.

**No AI attribution.** Never mention Claude, Claude Code, Anthropic or AI anywhere in a
commit: not in the summary, the body or a trailer. Do not add a `Co-Authored-By` line for
Claude, a "Generated with Claude Code" line, a session link or any similar credit. This
applies to pull requests, branch names and tags too.

### Message format

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>): <summary>

<body: what changed and why, wrapped at 72 characters>
```

- **type**: one of `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `build`, `ci`,
  `chore`, `style`, `data`.
- **scope** (optional): the area touched, e.g. `api`, `app`, `model`, `scripts`, `tests`,
  `docs`, `devcontainer`.
- **summary**: imperative mood ("add", not "added"), lowercase after the colon, no full
  stop, 50 characters or fewer.
- **body**: explain the reason for the change and anything a reviewer should know. Skip it
  only for trivial changes.
- **trailers**: none for Claude. Only add a trailer (such as `Co-Authored-By`) for a real
  human contributor, and only when the developer asks.

### Rules

- One logical change per commit. Do not mix refactors with behavior changes.
- No vague messages such as "update", "fixes", "final", "changes" or "wip".
- Run the tests before committing code changes, and say in the body if they were not run.
- Never commit secrets, `.env` files, raw or processed data, or large generated files.
- Do not commit straight to `main` unless asked; create a branch such as
  `feat/<short-name>` or `fix/<short-name>`.
- Only commit or push when asked.

### Examples

```
feat(api): add endpoint for emerging supplier search

Expose the emerging-supplier view through the API so the Streamlit
app no longer computes it client-side.
```

```
fix(model): exclude cancelled tenders from evidence index

Cancelled tenders were counted as related purchases, inflating
buyer scores for some product categories.
```

## Pull requests

- **At most 10 files changed per PR.** Keep each PR small and focused on one change so it
  is easy to review. If a task touches more than 10 files, split it into several PRs that
  each stand on their own (for example: refactor first, then the feature, then docs), and
  say in each description how they relate and in what order to merge them.
- Title follows the same Conventional Commits format as the summary line.
- Description covers what changed, why, and how it was tested.
- No mention of Claude or AI, and no "Generated with Claude Code" footer.
