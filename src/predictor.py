"""Inference helper shared by the Streamlit app and evaluation tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

from data_prep import clean_text
from routing import DEFAULT_CONFIDENCE_THRESHOLD, route_intent

DEFAULT_BUNDLE_PATH = Path(__file__).resolve().parent.parent / "models" / "queryroute_final.joblib"


@dataclass
class PredictionResult:
    """Structured prediction and routing decision for a single customer query."""

    raw_query: str
    cleaned_query: str
    predicted_intent: str
    confidence: float
    support_queue: str
    sla_priority: str
    is_low_confidence: bool
    top_k: list[tuple[str, float]]


class QueryRoutePredictor:
    """Load cached SentenceTransformer encoder + trained classifier for fast inference."""

    def __init__(self, bundle_path: Path = DEFAULT_BUNDLE_PATH) -> None:
        bundle = joblib.load(bundle_path)
        self.model_name: str = bundle["model_name"]
        self.embedding_model_name: str = bundle["embedding_model_name"]
        self.classifier = bundle["classifier"]
        self.labels: list[str] = list(self.classifier.classes_)
        self.default_threshold: float = float(bundle.get("default_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        self.val_metrics: dict = bundle.get("val_metrics", {})
        self.test_metrics: dict = bundle.get("test_metrics", {})
        self.encoder = SentenceTransformer(self.embedding_model_name)

    def predict(
        self,
        query: str,
        top_k: int = 3,
        confidence_threshold: float | None = None,
    ) -> PredictionResult:
        """Predict top-k intents and map the top intent to a support queue."""
        threshold = self.default_threshold if confidence_threshold is None else confidence_threshold
        cleaned = clean_text(query)
        if not cleaned:
            raise ValueError("Input query cannot be empty.")

        emb = self.encoder.encode(
            [cleaned],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(emb)[0]
        else:
            scores = self.classifier.decision_function(emb)[0]
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / np.sum(exp_scores)

        top_indices = np.argsort(probs)[::-1][:top_k]
        top_predictions = [(self.labels[idx], float(probs[idx])) for idx in top_indices]
        best_intent, best_conf = top_predictions[0]
        queue, sla, low_conf = route_intent(best_intent, best_conf, threshold=threshold)

        return PredictionResult(
            raw_query=query,
            cleaned_query=cleaned,
            predicted_intent=best_intent,
            confidence=best_conf,
            support_queue=queue,
            sla_priority=sla,
            is_low_confidence=low_conf,
            top_k=top_predictions,
        )
