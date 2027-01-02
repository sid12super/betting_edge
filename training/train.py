"""CLI for reproducible per-sport training and walk-forward evaluation.

Examples:
    python -m training.train --sample
    python -m training.train --db betting_edge.db
    python train_xgboost.py --sample
"""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from training.calibration import choose_calibrator
from training.constants import (
    CALIBRATOR_PATH,
    FEATURE_COLUMNS,
    META_PATH,
    MODEL_DIR,
    SPORTS,
    model_path_for_sport,
    sport_has_draw,
)
from training.evaluate import (
    class_names_for_sport,
    evaluate_sport,
    make_model,
    n_classes_for_sport,
    predict_proba_aligned,
)
from training.features import build_feature_frame
from training.metrics import summarize_predictions
from training.sample_data import load_sample_database, sample_files_available
from training.schema import load_matches, load_odds


def _fmt(metrics: Optional[Dict], key: str) -> str:
    if not metrics or key not in metrics:
        return "n/a"
    value = metrics[key]
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_eval_doc(results: Dict[str, Dict], path: Path, data_notes: Dict) -> None:
    lines = [
        "# Model evaluation",
        "",
        "Walk-forward evaluation of the per-sport XGBoost models. Features for a match",
        "use only games with an earlier kickoff. The previous production approach",
        "(one 3-class model on label-encoded team names, scored on training data) is",
        "re-fit here with the same walk-forward splits so the comparison is honest.",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Data source: {data_notes.get('source')}",
        f"- Database: `{data_notes.get('db_path')}`",
        "",
        "## What was measured",
        "",
        "- Time-based walk-forward by calendar month after a burn-in window.",
        "- Log loss, multiclass Brier score, accuracy, and top-label expected calibration error (ECE).",
        "- Baselines: training-window base rates; de-vigged bookmaker probabilities when odds exist.",
        "- Legacy baseline: label-encoded home/away team names, unknown teams mapped to -1, 3-class outputs.",
        "- Calibration: isotonic and Platt fit on the first half of walk-forward predictions and scored on the second half.",
        "",
        "## What was not measured",
        "",
        "- Live Odds API prices, because this environment had no `ODDS_API_KEY`.",
        "- football-data.org / CFBD / CBBD API pulls, because those keys were not available.",
        "- Closing-line value or betting ROI. Sample soccer odds are football-data.co.uk pre-closing/closing 1X2 prices, not the app's stored Odds API rows.",
        "- Neutral-site effects. The app schema has no neutral-site flag, so every sample game is treated as a home fixture.",
        "- College basketball 2026-27 games. The committed sample stops at the 2025-26 season.",
        "",
        "## Metrics",
        "",
    ]

    for sport, result in results.items():
        lines.append(f"### {sport}")
        lines.append("")
        if result.get("error"):
            lines.append(result["error"])
            lines.append("")
            continue
        lines.append(
            f"Matches available: {result['n_matches']}. Walk-forward scored: {result['n_eval']}."
        )
        lines.append("")
        lines.append("| Model | N | Accuracy | Log loss | Brier | ECE |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for label, key in (
            ("New per-sport model", "model"),
            ("Legacy team-id model", "legacy_team_ids"),
            ("Base rates", "base_rate"),
            ("De-vigged bookmaker", "bookmaker"),
        ):
            metrics = result.get(key)
            if not metrics:
                lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a |")
                continue
            n = metrics.get("coverage", metrics.get("n", result["n_eval"]))
            lines.append(
                f"| {label} | {n} | {_fmt(metrics, 'accuracy')} | {_fmt(metrics, 'log_loss')} | "
                f"{_fmt(metrics, 'brier')} | {_fmt(metrics, 'ece')} |"
            )
        lines.append("")
        calib = result.get("calibration") or {}
        if calib:
            raw = calib.get("raw_second_half") or {}
            cal = calib.get("calibrated_second_half") or {}
            lines.append("Calibration on the second half of walk-forward predictions:")
            lines.append("")
            lines.append(
                f"- Raw log loss {_fmt(raw, 'log_loss')}, ECE {_fmt(raw, 'ece')}."
            )
            if cal:
                lines.append(
                    f"- {calib.get('method')} log loss {_fmt(cal, 'log_loss')}, ECE {_fmt(cal, 'ece')}."
                )
                lines.append(
                    f"- Production calibrator kept: {'yes' if calib.get('used_in_production') else 'no'}."
                )
            else:
                lines.append("- Neither isotonic nor Platt improved log loss on the calibration slice.")
            lines.append("")
        if sport != "football":
            lines.append(
                "College football and basketball have no draw outcome. The legacy model still emits a draw probability; those probabilities were renormalized onto home/away for scoring."
            )
            lines.append("")
        if sport == "football" and not result.get("bookmaker"):
            lines.append("No usable bookmaker odds were available for the soccer baseline.")
            lines.append("")

    lines.extend(
        [
            "## How to retrain",
            "",
            "1. Populate `betting_edge.db` from the app (Manual Data Tools) using your API keys.",
            "2. Run `python -m training.train --db betting_edge.db`.",
            "3. Without keys, run `python -m training.train --sample` to rebuild from `data/sample/`.",
            "",
            "See the README training section for artifact paths and Cloud size notes.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def train_final_model(matches: pd.DataFrame, sport_type: str):
    feature_df = build_feature_frame(matches, sport_type).dropna(subset=["label"]).reset_index(drop=True)
    n_classes = n_classes_for_sport(sport_type)
    split = max(int(len(feature_df) * 0.85), 1)
    train_df = feature_df.iloc[:split]
    calib_df = feature_df.iloc[split:]
    model = make_model(sport_type)
    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df["label"].astype(int).to_numpy()
    model.fit(X_train, y_train)

    calibrator = None
    calib_info = {"method": None, "used": False}
    if len(calib_df) >= 40:
        X_cal = calib_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_cal = calib_df["label"].astype(int).to_numpy()
        raw = predict_proba_aligned(model, X_cal, n_classes)
        raw_loss = summarize_predictions(y_cal, raw, n_classes)["log_loss"]
        calibrator = choose_calibrator(raw, y_cal, raw_loss)
        if calibrator is not None:
            calib_info = {"method": calibrator.method, "used": True}
    return model, calibrator, feature_df, calib_info


def train_all(
    db_path: str,
    sports=SPORTS,
    eval_enabled: bool = True,
    docs_path: str = "docs/model_eval.md",
    data_source: str = "sqlite",
    docs_db_path: Optional[str] = None,
) -> Dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    odds_df = load_odds(db_path)
    results = {}
    calibrators = {}
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "sports": {},
        "data_source": data_source,
        "db_path": db_path,
    }

    for sport in sports:
        matches = load_matches(db_path, sport_type=sport, finished_only=True)
        if matches.empty:
            results[sport] = {
                "sport_type": sport,
                "n_matches": 0,
                "n_eval": 0,
                "error": f"No finished {sport} matches found.",
            }
            continue
        print(f"Training {sport} on {len(matches)} finished matches...")
        if eval_enabled:
            print(f"Walk-forward evaluation for {sport}...")
            sport_odds = odds_df if sport == "football" else None
            eval_result = evaluate_sport(matches, sport, odds_df=sport_odds)
            # Drop bulky arrays before JSON/meta use.
            eval_result.pop("predictions", None)
            results[sport] = eval_result
        else:
            results[sport] = {"sport_type": sport, "n_matches": int(len(matches))}

        model, calibrator, feature_df, calib_info = train_final_model(matches, sport)
        walk_forward = (results.get(sport) or {}).get("calibration") or {}
        if eval_enabled and walk_forward.get("used_in_production") is False:
            calibrator = None
            calib_info = {"method": None, "used": False}
        out_path = model_path_for_sport(sport)
        model.save_model(str(out_path))
        if calibrator is not None:
            calibrators[sport] = calibrator
        meta["sports"][sport] = {
            "n_matches": int(len(feature_df)),
            "n_classes": n_classes_for_sport(sport),
            "class_names": class_names_for_sport(sport),
            "has_draw": sport_has_draw(sport),
            "model_path": str(out_path),
            "calibration": calib_info,
            "eval": {k: v for k, v in results[sport].items() if k != "predictions"},
        }
        print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")

    with open(CALIBRATOR_PATH, "wb") as handle:
        pickle.dump(calibrators, handle)
    META_PATH.write_text(json.dumps(meta, indent=2, default=str))

    # Keep a soccer model at the historical path so older loaders still find a file.
    football_model = model_path_for_sport("football")
    if football_model.is_file():
        Path("xgb_model.json").write_bytes(football_model.read_bytes())

    write_eval_doc(
        results,
        Path(docs_path),
        {"source": data_source, "db_path": docs_db_path or db_path},
    )
    print(f"Wrote {docs_path}")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train per-sport Betting Edge models.")
    parser.add_argument("--db", default="betting_edge.db", help="SQLite path using the app schema.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Train from committed data/sample CSVs instead of a populated app database.",
    )
    parser.add_argument(
        "--sport",
        choices=["all", *SPORTS],
        default="all",
        help="Train one sport or all sports.",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Skip walk-forward evaluation.")
    parser.add_argument("--docs", default="docs/model_eval.md", help="Evaluation markdown path.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sports = SPORTS if args.sport == "all" else (args.sport,)
    db_path = args.db
    data_source = f"SQLite database {db_path}"
    tmp = None
    if args.sample:
        if not sample_files_available():
            print("Sample CSVs are missing from data/sample/.")
            return 1
        tmp = tempfile.NamedTemporaryFile(prefix="betting_edge_sample_", suffix=".db", delete=False)
        tmp.close()
        db_path = tmp.name
        load_sample_database(db_path)
        data_source = (
            "Committed sample CSVs in data/sample/ "
            "(football-data.co.uk, SportsDataverse CFB/CBB schedules). "
            "API keys were not used."
        )
        args.db = "temporary SQLite database built from data/sample/"
    elif not Path(db_path).is_file():
        if sample_files_available():
            print(f"{db_path} not found. Falling back to --sample.")
            return main(["--sample", "--sport", args.sport, "--docs", args.docs] + (["--skip-eval"] if args.skip_eval else []))
        print(f"No database at {db_path} and no sample CSVs found.")
        return 1

    train_all(
        db_path=db_path,
        sports=sports,
        eval_enabled=not args.skip_eval,
        docs_path=args.docs,
        data_source=data_source,
        docs_db_path=args.db if args.sample else db_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
