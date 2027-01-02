"""Load committed sample CSVs into the app SQLite schema."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from betting_edge.data import repository
from training.schema import ensure_schema

SAMPLE_DIR = Path("data/sample")

# The app schema uses a single integer primary key for every sport.
# Offset sample IDs so football-data sequential IDs and ESPN CFB/CBB IDs cannot collide.
SPORT_ID_OFFSET = {
    "football": 1_000_000,
    "college_football": 2_000_000_000,
    "basketball": 3_000_000_000,
}


def _sample_match_id(sport_type: str, raw_id) -> int:
    offset = SPORT_ID_OFFSET.get(sport_type, 0)
    return offset + int(raw_id)


def sample_files_available(sample_dir: Path = SAMPLE_DIR) -> bool:
    required = [
        sample_dir / "football_matches.csv",
        sample_dir / "college_football_matches.csv",
        sample_dir / "basketball_matches.csv",
    ]
    return all(path.is_file() for path in required)


def load_sample_database(db_path: str, sample_dir: Path = SAMPLE_DIR) -> str:
    """Create/replace a SQLite DB from sample CSVs. Returns db_path."""
    if not sample_files_available(sample_dir):
        raise FileNotFoundError(f"Sample CSVs not found in {sample_dir}")

    ensure_schema(db_path)
    conn = repository.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM matches")
    cursor.execute("DELETE FROM odds")

    frames = [
        pd.read_csv(sample_dir / "football_matches.csv"),
        pd.read_csv(sample_dir / "college_football_matches.csv"),
        pd.read_csv(sample_dir / "basketball_matches.csv"),
    ]
    now = datetime.utcnow().isoformat()
    for df in frames:
        for rec in df.to_dict("records"):
            cursor.execute(
                """
                INSERT OR REPLACE INTO matches (
                    match_id, sport_type, league_id, league_name, season, match_date,
                    home_team_id, home_team_name, away_team_id, away_team_name,
                    home_score, away_score, status, venue, last_updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _sample_match_id(rec["sport_type"], rec["match_id"]),
                    rec["sport_type"],
                    0,
                    rec.get("league_name"),
                    int(rec["season"]) if pd.notna(rec.get("season")) else None,
                    rec["match_date"],
                    int(rec["home_team_id"]) if pd.notna(rec.get("home_team_id")) else 0,
                    rec["home_team_name"],
                    int(rec["away_team_id"]) if pd.notna(rec.get("away_team_id")) else 0,
                    rec["away_team_name"],
                    int(rec["home_score"]),
                    int(rec["away_score"]),
                    rec.get("status") or "FINISHED",
                    "Unknown",
                    now,
                ),
            )

    odds_path = sample_dir / "football_odds.csv"
    if odds_path.is_file():
        odds = pd.read_csv(odds_path)
        # Sample odds are historical closing/pre-closing prices. Stamp them with the match date
        # so training/eval can join them; live freshness checks use last_updated separately.
        match_dates = pd.read_csv(sample_dir / "football_matches.csv")[["match_id", "match_date"]]
        odds = odds.merge(match_dates, on="match_id", how="left")
        for rec in odds.to_dict("records"):
            cursor.execute(
                """
                INSERT INTO odds (
                    match_id, bookmaker, bet_type, home_team_odds, draw_odds, away_team_odds, last_updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _sample_match_id("football", rec["match_id"]),
                    rec.get("bookmaker") or "Unknown",
                    "h2h",
                    rec.get("home_team_odds"),
                    rec.get("draw_odds"),
                    rec.get("away_team_odds"),
                    rec.get("match_date") or now,
                ),
            )

    conn.commit()
    conn.close()
    return db_path
