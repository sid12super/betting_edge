# Model evaluation

Walk-forward evaluation of the per-sport XGBoost models. Features for a match
use only games with an earlier kickoff. The previous production approach
(one 3-class model on label-encoded team names, scored on training data) is
re-fit here with the same walk-forward splits so the comparison is honest.

- Generated: 2027-01-02 16:11 UTC
- Data source: Committed sample CSVs in data/sample/ (football-data.co.uk, SportsDataverse CFB/CBB schedules). API keys were not used.
- Database: temporary SQLite database built from `data/sample/`

## What was measured

- Time-based walk-forward by calendar month after a burn-in window.
- Log loss, multiclass Brier score, accuracy, and top-label expected calibration error (ECE).
- Baselines: training-window base rates; de-vigged bookmaker probabilities when odds exist.
- Legacy baseline: label-encoded home/away team names, unknown teams mapped to -1, 3-class outputs.
- Calibration: isotonic and Platt fit on the first half of walk-forward predictions and scored on the second half.

## What was not measured

- Live Odds API prices, because this environment had no `ODDS_API_KEY`.
- football-data.org / CFBD / CBBD API pulls, because those keys were not available.
- Closing-line value or betting ROI. Sample soccer odds are football-data.co.uk pre-closing/closing 1X2 prices, not the app's stored Odds API rows.
- Neutral-site effects. The app schema has no neutral-site flag, so every sample game is treated as a home fixture.
- College basketball 2026-27 games. The committed sample stops at the 2025-26 season.

## Metrics

### football

Matches available: 9672. Walk-forward scored: 9351.

| Model | N | Accuracy | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| New per-sport model | 9351 | 0.5013 | 1.0236 | 0.6100 | 0.0367 |
| Legacy team-id model | 9351 | 0.4782 | 1.0426 | 0.6253 | 0.0083 |
| Base rates | 9351 | 0.4375 | 1.0726 | 0.6490 | 0.0038 |
| De-vigged bookmaker | 9351 | 0.5386 | 0.9705 | 0.5770 | 0.0144 |

Calibration on the second half of walk-forward predictions:

- Raw log loss 1.0039, ECE 0.0271.
- isotonic log loss 1.0014, ECE 0.0132.
- Production calibrator kept: yes.

### college_football

Matches available: 4600. Walk-forward scored: 4282.

| Model | N | Accuracy | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| New per-sport model | 4282 | 0.7050 | 0.5720 | 0.3886 | 0.0370 |
| Legacy team-id model | 4282 | 0.6350 | 0.6555 | 0.4587 | 0.0318 |
| Base rates | 4282 | 0.6289 | 0.6650 | 0.4716 | 0.0174 |
| De-vigged bookmaker | n/a | n/a | n/a | n/a | n/a |

Calibration on the second half of walk-forward predictions:

- Raw log loss 0.5404, ECE 0.0214.
- isotonic log loss 0.5533, ECE 0.0358.
- Production calibrator kept: no.

College football and basketball have no draw outcome. The legacy model still emits a draw probability; those probabilities were renormalized onto home/away for scoring.

### basketball

Matches available: 18835. Walk-forward scored: 17443.

| Model | N | Accuracy | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| New per-sport model | 17443 | 0.7078 | 0.5489 | 0.3745 | 0.0219 |
| Legacy team-id model | 17443 | 0.6611 | 0.6410 | 0.4477 | 0.0365 |
| Base rates | 17443 | 0.6619 | 0.6447 | 0.4517 | 0.0293 |
| De-vigged bookmaker | n/a | n/a | n/a | n/a | n/a |

Calibration on the second half of walk-forward predictions:

- Raw log loss 0.5480, ECE 0.0210.
- isotonic log loss 0.5470, ECE 0.0120.
- Production calibrator kept: yes.

College football and basketball have no draw outcome. The legacy model still emits a draw probability; those probabilities were renormalized onto home/away for scoring.

## How to retrain

1. Populate `betting_edge.db` from the app (Manual Data Tools) using your API keys.
2. Run `python -m training.train --db betting_edge.db`.
3. Without keys, run `python -m training.train --sample` to rebuild from `data/sample/`.

See the README training section for artifact paths and Cloud size notes.
