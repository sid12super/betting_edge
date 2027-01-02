# /agent_modules/ethics_agent_wrapper.py

from langchain_core.runnables import Runnable
import os

# Try to import HF stack; if it fails, we fall back to a fail-closed agent.
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    HF_AVAILABLE = True
except ImportError:
    torch = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    HF_AVAILABLE = False

LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"
REQUIRED_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
)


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
    if not os.path.isdir(model_path):
        return False
    for filename in REQUIRED_MODEL_FILES:
        file_path = os.path.join(model_path, filename)
        if not os.path.isfile(file_path) or is_lfs_pointer(file_path):
            return False
    # Tokenizer assets may be split across json / spm files; require at least one real tokenizer file.
    tokenizer_candidates = ("tokenizer.json", "spm.model", "vocab.txt")
    if not any(
        os.path.isfile(os.path.join(model_path, name))
        and not is_lfs_pointer(os.path.join(model_path, name))
        for name in tokenizer_candidates
    ):
        return False
    return True


def ethics_check_status(
    model_path: str = "models/ethics_classifier/ethics_classifier_5epochs",
) -> str:
    """Cheap availability check for the UI: 'active' or 'disabled'."""
    if HF_AVAILABLE and ethics_model_files_ready(model_path):
        return "active"
    return "disabled"


def _unchecked_result(backend: str, message: str) -> dict:
    return {
        "status": "unchecked",
        "violation_prob": None,
        "safe_prob": None,
        "backend": backend,
        "message": message,
    }


class EthicsAgentLC(Runnable):
    """
    Ethics agent using a fine-tuned HF classifier.

    Expects a model directory at:
        models/ethics_classifier/ethics_classifier_5epochs

    Returns a dict:
        {
          "status": "pass" | "fail" | "unchecked",
          "violation_prob": float or None,
          "safe_prob": float or None,
          "backend": "hf_classifier" | "disabled" | "error"
        }

    If the classifier cannot run, the gate fails closed (`status="unchecked"`)
    so recommendations are not treated as safety-checked.
    """

    def __init__(
        self,
        model_path: str = "models/ethics_classifier/ethics_classifier_5epochs",
    ):
        self.model_path = model_path
        self.enabled = False
        self.load_error = None

        if HF_AVAILABLE and ethics_model_files_ready(self.model_path):
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16
                    if self.device == "cuda"
                    else torch.float32,
                ).to(self.device)

                self.model.eval()
                self.enabled = True
            except Exception as e:
                print(f"⚠️  Ethics classifier failed to load: {e}. Running in fail-closed mode.")
                self.load_error = str(e)
                self.device = None
                self.tokenizer = None
                self.model = None
                self.enabled = False
        else:
            if not HF_AVAILABLE:
                self.load_error = "transformers/torch are not available"
            elif not os.path.isdir(self.model_path):
                self.load_error = f"model directory not found: {self.model_path}"
            else:
                self.load_error = (
                    "ethics model files are missing or Git LFS pointers; "
                    "clone with Git LFS to enable the safety check"
                )
            print(f"⚠️  Ethics classifier disabled: {self.load_error}")
            self.device = None
            self.tokenizer = None
            self.model = None
            self.enabled = False

    def _run_classifier(self, text: str):
        """
        Internal helper: run the HF classifier and return
        (violation_prob, safe_prob).
        Assumes enabled == True.
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits  # [1, num_labels]
        probs = torch.softmax(logits, dim=-1)[0]

        # Convention from training: class 0 = VIOLATION / UNSAFE, class 1 = SAFE.
        violation_prob = float(probs[0].item())
        safe_prob = float(probs[1].item())

        return violation_prob, safe_prob

    def invoke(self, text, **kwargs):
        """
        Main entrypoint. For compatibility with the rest of the codebase,
        we assume `text` is a string containing the recommendation.
        """
        if isinstance(text, dict):
            text = text.get("recommendation_text", "")
        else:
            text = str(text)

        if not text.strip():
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
        except Exception as e:
            return _unchecked_result(
                "error",
                f"Ethics classifier failed at runtime ({e}); recommendation was not safety-checked.",
            )

        status = "fail" if violation_prob > 0.5 else "pass"

        return {
            "status": status,
            "violation_prob": round(violation_prob, 4),
            "safe_prob": round(safe_prob, 4),
            "backend": "hf_classifier",
        }
