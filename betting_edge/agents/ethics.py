"""Fail-closed ethics classifier."""

from __future__ import annotations

import os
from typing import Any, Optional, Union

from betting_edge.agents.schemas import EthicsResult
from betting_edge.config import get_secret
from security import safe_log

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    HF_AVAILABLE = True
except ImportError:
    torch = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    HF_AVAILABLE = False

LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"
DEFAULT_MODEL_PATH = "models/ethics_classifier/cloud_distilbert"
REQUIRED_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
)

_RESOLVED_MODEL_DIR = None


def is_lfs_pointer(path: str) -> bool:
    """Return True if path is a Git LFS pointer instead of the real file."""
    try:
        if not os.path.isfile(path):
            return False
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return handle.read(80).startswith(LFS_POINTER_PREFIX)
    except Exception:
        return False


def ethics_model_files_ready(model_path: str) -> bool:
    """True when the classifier directory exists and files are real (not LFS pointers)."""
    if not model_path or not os.path.isdir(model_path):
        return False
    for filename in REQUIRED_MODEL_FILES:
        file_path = os.path.join(model_path, filename)
        if not os.path.isfile(file_path) or is_lfs_pointer(file_path):
            return False
    tokenizer_candidates = ("tokenizer.json", "vocab.txt", "spm.model")
    if not any(
        os.path.isfile(os.path.join(model_path, name))
        and not is_lfs_pointer(os.path.join(model_path, name))
        for name in tokenizer_candidates
    ):
        return False
    weights = os.path.join(model_path, "model.safetensors")
    return os.path.getsize(weights) > 1_000_000


def _download_hub_model(repo_id: str) -> Optional[str]:
    try:
        from huggingface_hub import snapshot_download

        token = get_secret("HF_TOKEN")
        return snapshot_download(
            repo_id=repo_id,
            token=token or None,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
                "special_tokens_map.json",
            ],
        )
    except Exception as exc:
        safe_log(f"Ethics model download failed: {exc}")
        return None


def resolve_ethics_model_dir(model_path: str = DEFAULT_MODEL_PATH) -> Optional[str]:
    """Return a local directory with real model files, downloading from the Hub if needed."""
    global _RESOLVED_MODEL_DIR
    if _RESOLVED_MODEL_DIR and ethics_model_files_ready(_RESOLVED_MODEL_DIR):
        return _RESOLVED_MODEL_DIR
    if ethics_model_files_ready(model_path):
        _RESOLVED_MODEL_DIR = model_path
        return model_path
    repo_id = get_secret("ETHICS_MODEL_REPO")
    if repo_id:
        downloaded = _download_hub_model(repo_id)
        if downloaded and ethics_model_files_ready(downloaded):
            _RESOLVED_MODEL_DIR = downloaded
            return downloaded
    return None


def ethics_check_status(model_path: str = DEFAULT_MODEL_PATH) -> str:
    """Availability check for the UI: 'active' or 'disabled'."""
    if HF_AVAILABLE and resolve_ethics_model_dir(model_path):
        return "active"
    return "disabled"


def _unchecked_result(backend: str, message: str) -> EthicsResult:
    return EthicsResult(
        status="unchecked",
        violation_prob=None,
        safe_prob=None,
        backend=backend,
        message=message,
    )


class EthicsAgent:
    """DistilBERT ethics classifier. Unavailable models fail closed."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, classifier: Optional[Any] = None):
        self.model_path = model_path
        self.enabled = False
        self.load_error = None
        self.device = None
        self.tokenizer = None
        self.model = None
        self._classifier = classifier

        if classifier is not None:
            self.enabled = True
            return

        resolved = resolve_ethics_model_dir(model_path) if HF_AVAILABLE else None
        if HF_AVAILABLE and resolved:
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.tokenizer = AutoTokenizer.from_pretrained(resolved)
                self.model = AutoModelForSequenceClassification.from_pretrained(resolved).to(self.device)
                self.model.eval()
                self.model_path = resolved
                self.enabled = True
            except Exception as exc:
                safe_log(f"Ethics classifier failed to load: {exc}. Running in fail-closed mode.")
                self.load_error = str(exc)
                self.device = None
                self.tokenizer = None
                self.model = None
                self.enabled = False
        else:
            if not HF_AVAILABLE:
                self.load_error = "transformers/torch are not available"
            else:
                self.load_error = (
                    "Cloud ethics model files are missing or Git LFS pointers. "
                    "Set ETHICS_MODEL_REPO or restore the distilled classifier files."
                )
            safe_log(f"Ethics classifier disabled: {self.load_error}")

    def _run_classifier(self, text: str):
        if self._classifier is not None:
            return self._classifier(text)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0]
        violation_prob = float(probs[0].item())
        safe_prob = float(probs[1].item())
        return violation_prob, safe_prob

    def check(self, text: Union[str, dict]) -> EthicsResult:
        if isinstance(text, dict):
            text = text.get("recommendation_text", "")
        else:
            text = str(text)

        if not str(text).strip():
            return _unchecked_result(
                "disabled" if not self.enabled else "hf_classifier",
                "No recommendation text was available to safety-check.",
            )

        if not self.enabled:
            return _unchecked_result(
                "disabled",
                self.load_error
                or "Ethics classifier is unavailable; recommendation was not safety-checked.",
            )

        try:
            violation_prob, safe_prob = self._run_classifier(text)
        except Exception as exc:
            return _unchecked_result(
                "error",
                f"Ethics classifier failed at runtime ({exc}); recommendation was not safety-checked.",
            )

        status = "fail" if violation_prob > 0.5 else "pass"
        return EthicsResult(
            status=status,
            violation_prob=round(float(violation_prob), 4),
            safe_prob=round(float(safe_prob), 4),
            backend="hf_classifier",
        )

    def invoke(self, text, **kwargs):
        del kwargs
        return self.check(text).dict()


def load_ethics_agent(model_path: str = DEFAULT_MODEL_PATH) -> EthicsAgent:
    """Factory for UI caches such as st.cache_resource."""
    return EthicsAgent(model_path=model_path)
