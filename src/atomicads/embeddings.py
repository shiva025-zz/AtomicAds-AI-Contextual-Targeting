"""Optional local Sentence Transformer semantic similarity provider."""

from __future__ import annotations

from typing import Any

from atomicads.relevance import NEGATIVE_REFERENCE_DOCS, POSITIVE_REFERENCE_DOCS


class SentenceTransformerSemanticScorer:
    """Compare URL/content text to campaign-topic references using local embeddings.

    The heavy dependency and model weights are loaded only when this class is
    explicitly constructed. The default pipeline uses no model download or API.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model: Any | None = None,
    ) -> None:
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Semantic scoring needs the optional extra: pip install -e '.[semantic]'"
                ) from exc
            model = SentenceTransformer(model_name, device="cpu")
        self.model = model
        self.model_name = model_name
        self.positive_count = len(POSITIVE_REFERENCE_DOCS)
        references = list(POSITIVE_REFERENCE_DOCS) + list(NEGATIVE_REFERENCE_DOCS)
        self.reference_embeddings = model.encode(
            references,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def score_texts(self, texts: list[str]) -> list[tuple[float, float]]:
        """Return strongest positive and negative cosine similarities per text."""
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        results = []
        for vector in vectors:
            scores = [float(vector @ reference) for reference in self.reference_embeddings]
            positive = max(scores[: self.positive_count], default=0.0)
            negative = max(scores[self.positive_count :], default=0.0)
            results.append((positive, negative))
        return results
