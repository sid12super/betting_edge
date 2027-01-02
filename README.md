# ⚽ Betting Edge

AI-powered sports betting analysis. Ask a question in plain English, get back a probability-driven recommendation with a risk profile, value edge calculation, and an ethics check — all in one pipeline.

Supports **Soccer (Football)**, **College Football**, and **College Basketball**.



---

## ⚡ Before You Test — Avoid Cold Start

Streamlit Cloud sleeps the app after inactivity. On a cold start the first query can be slow or time out before the agent is ready. Follow these steps every time you open the app:

### Step 1 — Wake & Initialize
1. Open the app URL
2. In the **left sidebar**, select your sport (Soccer / College Football / Basketball)
3. Click **🔌 Initialize Agent** — wait for the green success message
   > This warms up the DataAgent, connects to the database, and loads the Odds API client. Do not skip this step.

### Step 2 — Fetch Match Data (first time or after a long gap)
If the Dashboard shows low match counts, pull fresh data before querying:
1. In the sidebar, expand **🛠️ Manual Data Tools**
2. Select the league and season you want
3. Click **📥 Fetch Matches** — wait for the stored count confirmation
   > Fetched matches are saved to the local database and persist across sessions.

### Step 3 — Run a Query
1. Go to the **🤖 AI Assistant** tab
2. Set your **Risk Tolerance** slider (Low / Medium / High)
3. Type your query and click **🚀 Run Initial Query**
4. Select a match from the results
5. Click **▶️ Run Deep Analysis**

---

## How It Works

A query goes through 6 agents in sequence:

```
Your question → Query Parser → Prediction → Verification → Behavior → Recommendation → Ethics Check
```

### 1. Query Parser (NLP)
Converts your natural-language question into structured parameters the pipeline can use.
See the **[Accepted Query Formats](#-accepted-query-formats)** section below.

### 2. Prediction Model (XGBoost)
Uses a separate model for soccer, college football, and college basketball. Features are computed only from matches before kickoff: Elo-style ratings, recent form, goals/points for and against, and rest days.

Outputs probabilities for the selected match:

| Metric | What it means |
|---|---|
| **Home Win %** | Probability the home team wins |
| **Draw %** | Probability the match ends level. Always `0` for college football and basketball |
| **Away Win %** | Probability the away team wins |
| **Predicted Winner** | The outcome with the highest probability |

Walk-forward metrics are in [`docs/model_eval.md`](docs/model_eval.md). Retraining instructions are below.

### 3. Value Verification
Compares the model's probabilities against bookmaker odds after removing the bookmaker margin.

| Metric | What it means |
|---|---|
| **Raw Value Edge** | `model probability − de-vigged market probability`. Positive = the model thinks the market is underpricing that outcome |
| **Rating** | Low / Medium / High — how significant the edge is |
| **Confidence** | How strongly the model and market agree |
| **Recommended Bet Side** | The outcome with the best value given your risk setting |

### 4. Behavior Agent (DQN)
Uses your **Risk Tolerance** slider to classify how you should approach the bet.

| Bucket | Meaning |
|---|---|
| **SAFE_PICK** | Back the most probable outcome — lower return, lower risk |
| **VALUE_BET** | Back the highest-edge outcome — balanced risk/return |
| **HIGH_RISK** | Aggressive edge bet — small stake, high potential return |
| **EXPLANATION_ONLY** | No bet suggested — analysis only |

**Risk Factor** is a 0–1 score derived from the match edge and your risk profile. Higher = more aggressive action.

**Suggested Stake** scales your per-pick budget by the bucket's fraction:
- SAFE_PICK → 50% of budget
- VALUE_BET → 35%
- HIGH_RISK → 15%
- EXPLANATION_ONLY → $0

### 5. Final Recommendation (LLM)
Claude Haiku writes a concise summary combining prediction, edge, and behavior guidance into plain English. Set `ANTHROPIC_MODEL` to `claude-sonnet-5-6` if you want Sonnet instead.

### 6. Ethics & Safety Check
A distilled DistilBERT classifier screens the recommendation text. It was trained to match the original DeBERTa ethics teacher, which is too large for Streamlit Community Cloud.

| Result | Meaning |
|---|---|
| **PASS** | Recommendation is safe to display |
| **FAIL** | Potential responsible-gambling violation detected — bet suggestion is blocked automatically |
| **UNCHECKED** | Classifier unavailable (for example Git LFS files were not pulled) — bet suggestion is blocked and the UI flags that the text was not safety-checked |

---

## 💬 Accepted Query Formats

The query parser accepts plain English. You do not need to use exact team names or league codes.

### Single team queries
```
Liverpool matches
Arsenal Premier League games
Bayern Munich this season
Real Madrid la liga 2023
```

### Head-to-head fixture queries
```
Arsenal vs Liverpool
Man City against Chelsea
Bayern vs Dortmund
PSG vs Real Madrid
```

### With league or competition
```
Liverpool Premier League matches
Barcelona La Liga
Chelsea Champions League
Man City UEFA Champions League fixtures
```

### With time / season
```
Liverpool matches last season
Arsenal 2023
Bayern this season
Real Madrid last year
```

### College sports
```
Alabama college football 2024
Duke basketball games
Michigan Wolverines last season
```

### What the parser handles automatically
- **Abbreviations** — "Man City" → Manchester City FC, "PSG" → Paris Saint-Germain FC, "Barca" → FC Barcelona
- **Partial names** — "Bayern" → FC Bayern München, "Atletico" → Club Atlético de Madrid
- **League aliases** — "La Liga" → Primera Division, "Champions League" → UEFA Champions League, "PL" → Premier League
- **Typos & fuzzy matches** — close spellings are matched against the actual team database
- **Temporal expressions** — "last season", "this year", "2023" are resolved to the correct season year
- **Fixture direction** — "Arsenal vs Liverpool" and "Liverpool vs Arsenal" both find the same match

---

## 🚀 Quick Start

**1. Clone and install**
```bash
git clone https://github.com/BettingApp-hcai/betting_edge.git
cd betting_edge
python3 -m venv betenv
source betenv/bin/activate   # Windows: betenv\Scripts\activate
pip install -r requirements.txt
```

**2. Create a `.env` file** (or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`)
```
API_KEY_FOOTBALL=<football-data.org key>
API_KEY_CFB=<college football data key>
API_KEY_BASKETBALL=<college basketball data key>
ANTHROPIC_API_KEY=<Anthropic key>
ODDS_API_KEY=<The Odds API key>
# Optional. Defaults to Claude Haiku.
# ANTHROPIC_MODEL=claude-haiku-5-5
```

The app reads Streamlit secrets first, then environment variables / `.env`.

**3. Run**
```bash
streamlit run app.py
# Streamlit Cloud still starts from the shim:
streamlit run streamlit_app.py
```

The app starts even if keys are missing and shows which secrets still need to be set.

**4. Retrain the prediction models**
```bash
# After the app has stored finished matches in betting_edge.db:
python -m training.train --db betting_edge.db

# Without API keys, rebuild from the committed sample CSVs:
python -m training.train --sample
```

`python train_xgboost.py --sample` is the same command. Artifacts are written to `models/football_xgb.json`, `models/college_football_xgb.json`, `models/basketball_xgb.json`, `models/calibrators.pkl`, and `models/predictor_meta.json`. A copy of the soccer model is also saved as `xgb_model.json`. These files are small enough for Streamlit Community Cloud and do not use Git LFS.

The committed models were trained on sample CSVs. CollegeFootballData and CollegeBasketballData often store school names (`Duke`, `Appalachian State`) while the sample files use other labels (`Duke Blue Devils`, `App State`). `training.team_keys` and `betting_edge.data.team_names` map those common API names onto the sample keys so live college teams can reuse sample history. After you fetch finished matches with real API keys, retrain from `betting_edge.db` (`python -m training.train --db betting_edge.db`). That rebuild uses the same names the app stores, so the sample-to-API mapping is no longer needed.

Stored odds older than `ODDS_STALENESS_HOURS` (default 6) are treated as stale. Override that window with the `ODDS_STALENESS_HOURS` environment variable. Live odds lookup uses the same freshness rule: a stale stored row is ignored and a cached Odds API fetch is attempted instead.

---

## 📁 Project Structure

```
app.py                                # Streamlit entrypoint
streamlit_app.py                      # Streamlit Cloud shim that runs app.py
ui/                                   # Streamlit screens and session helpers
│   ├── sidebar.py
│   ├── assistant_tab.py
│   ├── scan.py
│   ├── dashboard.py
│   ├── stats.py
│   ├── odds.py
│   ├── admin.py
│   ├── components.py
│   ├── styles.py
│   ├── helpers.py
│   └── state.py
betting_edge/                         # Application package (Wave 1 foundation)
│   ├── config.py                     # Secrets, DB path, sports, leagues, limits
│   └── data/
│       ├── providers.py              # football-data.org, CFBD, CBBD, Odds API
│       ├── repository.py             # SQLite access
│       └── team_names.py             # Aliases and fuzzy matching
agent_modules/
│   ├── prediction_agent_wrapper.py   # XGBoost probabilities
│   ├── verification_agent_wrapper.py # Odds & value edge
│   ├── behavior_agent_wrapper.py     # DQN risk profiling
│   ├── recommendation_agent_wrapper.py
│   └── ethics_agent_wrapper.py       # DistilBERT safety check
pipelines/
│   └── pipeline.py                   # Orchestrates all agents
models/
│   ├── dqn_model.pth
│   ├── football_xgb.json
│   ├── college_football_xgb.json
│   ├── basketball_xgb.json
│   └── ethics_classifier/
training/                             # Feature pipeline, walk-forward eval, CLI
data/sample/                          # Cached sample matches/odds for retraining without keys
docs/REFACTOR_PLAN.md                 # Wave ownership and review rubric
docs/model_eval.md                    # Walk-forward metrics
data_agent.py                         # Deprecated DataAgent compatibility wrapper
odds_agent.py                         # Deprecated OddsAgent re-export
query_agent.py                        # NLP query parser
llm_client.py                         # Lazy Anthropic Claude client
config.py                             # Deprecated re-export of betting_edge.config
team_matching.py                      # Deprecated re-export of team_names
utils.py
pyproject.toml
requirements.txt                      # Installed by Streamlit Cloud
```

See `docs/REFACTOR_PLAN.md` for the remaining agents wave.

---

## ⚙️ API Keys Required

| Key | Source |
|---|---|
| `API_KEY_FOOTBALL` | [football-data.org](https://www.football-data.org) |
| `API_KEY_CFB` | [collegefootballdata.com](https://collegefootballdata.com) |
| `API_KEY_BASKETBALL` | [collegebasketballdata.com](https://collegebasketballdata.com) |
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `ANTHROPIC_MODEL` | Optional. Defaults to `claude-haiku-5-5`. Use `claude-sonnet-5-6` for Sonnet. |
| `ODDS_API_KEY` | [the-odds-api.com](https://the-odds-api.com) |
| `ETHICS_MODEL_REPO` | Optional Hugging Face repo id for the distilled ethics model if Git LFS files are unavailable |
| `HF_TOKEN` | Optional Hugging Face token, only needed if `ETHICS_MODEL_REPO` is private |

On Streamlit Community Cloud, add the same names under **App settings → Secrets**. The ethics classifier is stored in Git LFS; if those files are missing, the app still starts but fails closed and blocks bet suggestions.

---

## Security

This app is meant to run publicly. Protections in this repo:

- API keys are never shown in the UI. The sidebar only reports Set / Missing.
- Tracebacks are hidden from the browser via `.streamlit/config.toml` (`client.showErrorDetails = false`).
- Logged and displayed errors are redacted so keys, bearer tokens, and `apiKey=` URLs are not echoed.
- Assistant queries are length-capped and wrapped as untrusted data before they reach Claude. Prompts never include API keys or environment dumps.
- LLM calls, Scan Mode, live odds lookups, and admin data fetches are rate-limited per session, with TTL caching on Odds API responses.
- Manual Data Tools write to the database and call paid sports APIs, so they stay hidden unless `ADMIN_PASSWORD` is set and entered.

Configure these in Streamlit Cloud **Secrets** (or local `.streamlit/secrets.toml` / `.env`):

| Name | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes, for queries | Claude access |
| `ANTHROPIC_MODEL` | No | Defaults to `claude-haiku-5-5` |
| `API_KEY_FOOTBALL` / `API_KEY_CFB` / `API_KEY_BASKETBALL` | Yes, per sport | Match data |
| `ODDS_API_KEY` | Yes, for odds | The Odds API |
| `ADMIN_PASSWORD` | Strongly recommended on a public app | Unlocks Manual Data Tools |
| `MAX_QUERY_CHARS` | No | Default `400` |
| `SCAN_MATCH_LIMIT` | No | Default `12`, max `20` |
| `LLM_COOLDOWN_SECONDS` / `LLM_MAX_CALLS_PER_WINDOW` | No | Defaults `8` / `12` |
| `ODDS_CACHE_TTL_SECONDS` | No | Default `300` |

Rate-limit counters live in the running process. They reduce casual abuse; they are not a substitute for provider-side usage caps. Set spend limits on the Anthropic, Odds API, and sports-data accounts.
