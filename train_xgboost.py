"""Backward-compatible entry point for model training.

The old script trained one label-encoded team-id model and scored it on the
training data. Training now lives in `training.train` and writes per-sport
artifacts under `models/`.
"""

from training.train import main


if __name__ == "__main__":
    raise SystemExit(main())
