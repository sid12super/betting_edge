# Sample training data

These CSVs are compact extracts used when API keys are not available.

| File | Source | Coverage |
|---|---|---|
| `football_matches.csv` | [football-data.co.uk](https://www.football-data.co.uk) results | Premier League, La Liga, Serie A, Bundesliga, Ligue 1, 2021-22 through 2026-27 (completed matches only) |
| `football_odds.csv` | Same football-data.co.uk files | Bet365, Pinnacle when present, market average, and market max 1X2 prices |
| `college_football_matches.csv` | SportsDataverse / cfbfastR schedules (CollegeFootballData + ESPN) | Completed games, 2022 through 2026 seasons |
| `basketball_matches.csv` | SportsDataverse ESPN men's college basketball schedules | Completed games, 2023-24 through 2025-26 seasons |

The live app stores matches from football-data.org, CollegeFootballData, and CollegeBasketballData. Team names in this sample can differ from those APIs. `training.team_keys.team_key` maps common soccer aliases and common CFBD/CBBD school names onto the sample keys. After you fetch matches with real API keys, retrain from `betting_edge.db` so ratings use the same names the app stores. That retrain makes the sample-to-API mapping unnecessary.

Rebuild command (from the repo root, after downloading the public source files):

```bash
python -m training.train --sample
```

`--sample` loads these CSVs into an in-memory / temp SQLite database that matches the app schema, then trains.
