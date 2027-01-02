# Betting Edge refactor plan

This document is the coordination map for the multi-PR restructure. Each wave
has a named session, a file-ownership boundary, and a reviewer that scores the
PR on behavior preservation plus real cleanup.

The public Streamlit Community Cloud app still starts from `streamlit_app.py`.
Until the UI wave lands, that file remains the configured entrypoint.

## Goals

- Keep the deployed app behaving the same while the code moves into packages.
- Give later sessions a stable foundation: config, data access, and tests.
- Avoid merge conflicts by assigning each file to one PR.
- Leave `training/` and model artifacts to the prediction-model rebuild.

## Waves

### Wave 1 (parallel, from current `main`)

| Session | PR | Purpose |
|---|---|---|
| Foundation & data layer | W1 foundation | Create `betting_edge/` config + data package, compatibility shims, `pyproject.toml`, this plan, and tests. |
| Prediction model rebuild | W1 model | Rebuild the prediction model under `training/` and refresh model artifacts. Do not edit foundation files. |

Wave 1 PRs may land in either order. They must not edit each other's files.

### Wave 2 (parallel, after the foundation PR merges)

| Session | PR | Purpose |
|---|---|---|
| UI split | W2 UI | Move Streamlit screens into `ui/`, add `app.py`, and keep `streamlit_app.py` as a thin shim so Cloud's entrypoint still works. |
| Agents & pipeline | W2 agents | Move query, prediction, verification, behavior, recommendation, ethics, and orchestration into `betting_edge/agents/` and `betting_edge/pipeline.py`. |

Wave 2 starts only after the foundation PR is on `main`. The two Wave 2 PRs
run in parallel and must stay inside their ownership lists.

### Reviewer session

After each PR is opened, a reviewer session scores it. The reviewer does not
implement features. It reads the PR diff and judges:

1. **Behavior:** Does the Streamlit app still start, query, scan, and show odds
   the same way, aside from documented bug fixes?
2. **Improvements:** Were duplicates removed, SQL/HTTP/config centralized, and
   tests added for the moved code?
3. **Deletions:** Was dead or duplicated code actually deleted, rather than
   copied into a new module and left behind?
4. **Boundaries:** Did the PR stay inside its file-ownership list?
5. **Compatibility:** Do the documented shims still satisfy existing imports?
6. **Safety:** Are secrets still redacted, ethics still fail-closed, and rate
   limits still applied?

Score each item `pass`, `partial`, or `fail`, then give an overall
`ready`, `needs changes`, or `blocked`. A PR is not ready if behavior
regressed or if it edited files owned by another open session.

## Target layout

```
app.py                         # W2 UI: new Streamlit entrypoint
streamlit_app.py               # W2 UI: thin shim for Streamlit Cloud
ui/                            # W2 UI
  sidebar.py
  assistant_tab.py
  scan.py
  dashboard.py
  stats.py
  odds.py
  components.py
betting_edge/
  config.py                    # W1 foundation
  data/                        # W1 foundation
    providers.py
    repository.py
    team_names.py
  agents/                      # W2 agents
  pipeline.py                  # W2 agents
models/                        # W1 model (artifacts only as needed)
training/                      # W1 model
tests/
pyproject.toml                 # W1 foundation
requirements.txt               # Streamlit Cloud install source; pins unchanged
```

## File ownership

### W1 foundation (this PR)

Owns:

- `betting_edge/__init__.py`
- `betting_edge/config.py`
- `betting_edge/data/**`
- `betting_edge/agents/__init__.py` (empty package placeholder only)
- `config.py`, `team_matching.py`, `odds_agent.py` (deprecated shims)
- `data_agent.py` (thin compatibility wrapper)
- `query_agent.py` (matching moved out; parser stays until W2 agents)
- `utils.py` SQL helpers (now call the repository)
- `security.py` (reads rate-limit defaults from config)
- `streamlit_app.py` only for replacing duplicated league maps and inline SQL
- `pyproject.toml`, `docs/REFACTOR_PLAN.md`, `README.md` structure notes
- `tests/test_config.py`, `tests/test_repository.py`, `tests/test_team_names.py`,
  `tests/test_providers.py`

Must not edit:

- `training/**`
- `train_xgboost.py`
- `xgb_model.json`, `team_mappings.pkl`
- `models/**`
- `agent_modules/prediction_agent_wrapper.py`

### W1 model rebuild

Owns:

- `training/**`
- `train_xgboost.py` (may move into `training/`)
- `xgb_model.json`, `team_mappings.pkl`
- `models/**` prediction artifacts
- `agent_modules/prediction_agent_wrapper.py`
- prediction-specific tests

Must not edit foundation config/data modules, `streamlit_app.py`, or agent
wrappers other than prediction.

If the rebuilt model still needs the SQLite path, import `DB_PATH` from
`config` or `betting_edge.config`. Do not copy a second DB path constant.

### W2 UI split

Owns:

- `app.py` (new)
- `ui/**` (new)
- `streamlit_app.py` (reduce to a shim that runs `app.py`)
- UI-only helpers currently in `streamlit_app.py`

Must not rewrite `betting_edge/data/**` or agent logic. Call the repository
and config APIs that Wave 1 already exposed. Keep Cloud pointed at
`streamlit_app.py`.

### W2 agents & pipeline

Owns:

- `betting_edge/agents/**`
- `betting_edge/pipeline.py`
- `query_agent.py`, `data_agent.py`, `odds_agent.py` (finish the move; keep
  shims until callers are updated)
- `agent_modules/**` except prediction, unless the UI/model PRs already landed
- `pipelines/pipeline.py`
- `llm_client.py`

Must not restyle the UI or change `training/`. Import config, providers,
repository, and team names from `betting_edge`.

## Compatibility shims after Wave 1

These root modules stay importable so Wave 2 can migrate callers gradually:

| Old import | New home |
|---|---|
| `config` | `betting_edge.config` |
| `team_matching` | `betting_edge.data.team_names` |
| `odds_agent.OddsAgent` | `betting_edge.data.providers.OddsAgent` |
| `data_agent.DataAgent` | wrapper over providers + repository |
| `query_agent.fuzzy_match_team` / `fuzzy_match_league` | `betting_edge.data.team_names` |
| `utils.fetch_matches_from_db` / `get_unique_leagues` | `betting_edge.data.repository` |

`requirements.txt` remains what Streamlit Cloud installs. `pyproject.toml`
holds project metadata and the existing ruff/pytest settings. Dependency
upgrades are out of scope; pins must keep working on Python 3.10.

## Wave 2 notes

- Import settings from `betting_edge.config`. The root `config.py` shim is
  temporary.
- League ids, scan labels, odds keys, season helpers, and rate-limit defaults
  live only in `betting_edge.config`. Do not reintroduce inline copies.
- All SQLite access should go through `betting_edge.data.repository`.
- HTTP calls for football-data.org, CFBD, CBBD, and The Odds API live in
  `betting_edge.data.providers`.
- Team-name normalization and fuzzy matching live in
  `betting_edge.data.team_names`. Query parsing still lives in
  `query_agent.py` until the agents PR moves it.
- `DataAgent.fetch_odds` still owns the odds-matching workflow. The agents PR
  can move that workflow later; Wave 1 only extracted the HTTP, SQL, and name
  matching pieces it uses.
- Do not change Streamlit Cloud's entrypoint until the UI shim is in place.

## Suggested session order inside each wave

Wave 1 sessions can start together. Wave 2 sessions should both branch from
`main` after the foundation merge, not from each other.

1. Foundation PR opens and is reviewed.
2. Model rebuild PR opens and is reviewed.
3. After foundation merges, UI split and agents/pipeline start together.
4. Reviewer scores each Wave 2 PR against this ownership map.
5. Merge Wave 2 only after both PRs are green and the Cloud entrypoint still
   resolves.
