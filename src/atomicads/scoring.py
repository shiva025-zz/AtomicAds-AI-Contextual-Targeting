"""Explainable URL-first relevance scoring with a compact TF-IDF signal."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from atomicads.data.features import URLFeatures, extract_url_features
from atomicads.relevance import (
    NEGATIVE_CUES,
    NEGATIVE_REFERENCE_DOCS,
    POSITIVE_CUES,
    POSITIVE_REFERENCE_DOCS,
)


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    common = left.keys() & right.keys()
    dot = sum(left[k] * right[k] for k in common)
    norm_left = math.sqrt(sum(value * value for value in left.values()))
    norm_right = math.sqrt(sum(value * value for value in right.values()))
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


class BriefTfidf:
    """Tiny dependency-free TF-IDF index over fixed positive/negative topics."""

    def __init__(self) -> None:
        self.docs = [("positive", doc) for doc in POSITIVE_REFERENCE_DOCS]
        self.docs += [("negative", doc) for doc in NEGATIVE_REFERENCE_DOCS]
        tokenized = [self._tokens(doc) for _, doc in self.docs]
        document_frequency = Counter(token for doc in tokenized for token in set(doc))
        self.idf = {
            token: math.log((1 + len(tokenized)) / (1 + count)) + 1
            for token, count in document_frequency.items()
        }
        self.vectors = [self._vector(tokens) for tokens in tokenized]

    @staticmethod
    def _tokens(text: str | tuple[str, ...]) -> list[str]:
        if isinstance(text, tuple):
            return list(text)
        return re.findall(r"[a-z]+", text.lower())

    def _vector(self, tokens: list[str]) -> Counter[str]:
        counts = Counter(tokens)
        return Counter({term: count * self.idf.get(term, 0.0) for term, count in counts.items()})

    def similarities(self, tokens: tuple[str, ...]) -> tuple[float, float]:
        query = self._vector(self._tokens(tokens))
        positive = [
            _cosine(query, vector)
            for (kind, _), vector in zip(self.docs, self.vectors)
            if kind == "positive"
        ]
        negative = [
            _cosine(query, vector)
            for (kind, _), vector in zip(self.docs, self.vectors)
            if kind == "negative"
        ]
        return max(positive, default=0.0), max(negative, default=0.0)


@dataclass(frozen=True)
class RelevanceResult:
    score: int
    scored_from: str
    reason: str
    confidence: float
    needs_crawl: bool
    features: URLFeatures


def _patterns(cues):
    return tuple(
        (label, tuple(tuple(re.findall(r"[a-z]+", phrase.lower())) for phrase in phrases), weight)
        for label, (phrases, weight) in cues.items()
    )


_POSITIVE_PATTERNS = _patterns(POSITIVE_CUES)
_NEGATIVE_PATTERNS = _patterns(NEGATIVE_CUES)
_MAX_PHRASE_LENGTH = max(
    len(phrase)
    for _, patterns, _ in (*_POSITIVE_PATTERNS, *_NEGATIVE_PATTERNS)
    for phrase in patterns
)


class URLRelevanceScorer:
    """Score a page's URL using explicit topics and reference-document TF-IDF.

    This baseline is deterministic and offline. It is not a calibrated
    probability and has not been trained on human relevance labels.
    """

    def __init__(self, semantic_model=None) -> None:
        self.tfidf = BriefTfidf()
        self.semantic_model = semantic_model
        self.semantic_model_name = getattr(semantic_model, "model_name", None)

    def score_many(self, urls: list[str]) -> list[RelevanceResult]:
        """Score a batch, batching optional transformer inference efficiently."""
        features = [extract_url_features(url) for url in urls]
        semantic = None
        if self.semantic_model is not None:
            texts = [" ".join(item.tokens) for item in features]
            semantic = self.semantic_model.score_texts(texts)
            if len(semantic) != len(features):
                raise ValueError("Semantic scorer returned a different number of rows than requested")
        return [
            self._score_tokens(
                item.tokens,
                item,
                "url",
                semantic[index] if semantic is not None else None,
            )
            for index, item in enumerate(features)
        ]

    def score(self, url: str) -> RelevanceResult:
        return self.score_many([url])[0]

    def score_content(self, url: str, title: str, text: str) -> RelevanceResult:
        """Rescore fetched page text while retaining URL structure as evidence."""
        features = extract_url_features(url)
        content_tokens = tuple(re.findall(r"[a-z]+", f"{title} {text}".lower()))[:10000]
        semantic = self.semantic_model.score_texts([f"{title} {text[:8000]}"])[0] if self.semantic_model else None
        return self._score_tokens(content_tokens, features, "crawl", semantic)

    def score_crawl_result(self, result) -> RelevanceResult:
        """Use extracted content or transparently fall back after a crawl failure."""
        if result.outcome == "crawled" and result.content is not None:
            return self.score_content(result.url, result.content.title, result.content.text)
        fallback = self.score(result.url)
        if result.outcome == "skipped":
            return RelevanceResult(
                score=fallback.score,
                scored_from="url",
                reason=f"crawl skipped ({result.reason}); URL evidence: {fallback.reason}",
                confidence=fallback.confidence,
                needs_crawl=True,
                features=fallback.features,
            )
        return RelevanceResult(
            score=fallback.score,
            scored_from="crawl_failed",
            reason=f"crawl failed ({result.reason}); URL evidence: {fallback.reason}",
            confidence=fallback.confidence,
            needs_crawl=False,
            features=fallback.features,
        )

    def _score_tokens(self, tokens: tuple[str, ...], features: URLFeatures, scored_from: str, semantic=None) -> RelevanceResult:
        ngrams = {
            tokens[start : start + size]
            for size in range(1, _MAX_PHRASE_LENGTH + 1)
            for start in range(max(0, len(tokens) - size + 1))
        }
        positive_hits = [
            (label, weight)
            for label, phrases, weight in _POSITIVE_PATTERNS
            if any(phrase in ngrams for phrase in phrases)
        ]
        negative_hits = [
            (label, weight)
            for label, phrases, weight in _NEGATIVE_PATTERNS
            if any(phrase in ngrams for phrase in phrases)
        ]
        pos_strength = sum(weight for _, weight in positive_hits)
        neg_strength = sum(weight for _, weight in negative_hits)
        keyword_score = 35 + min(5.0, pos_strength) * 11 - min(3.0, neg_strength) * 18
        pos_similarity, neg_similarity = self.tfidf.similarities(tokens)
        tfidf_score = 50 + 100 * (pos_similarity - neg_similarity)
        if semantic is None:
            blended = round(0.8 * keyword_score + 0.2 * tfidf_score)
        else:
            semantic_score = 50 + 100 * (semantic[0] - semantic[1])
            blended = round(0.65 * keyword_score + 0.15 * tfidf_score + 0.20 * semantic_score)
        blended = max(0, min(100, blended))
        if features.geography_hint == "non_us":
            blended = min(blended, 35)

        evidence_count = len(positive_hits) + len(negative_hits)
        confidence = min(0.96, 0.35 + min(len(tokens), 5) * 0.07 + (0.18 if evidence_count else 0.0))
        if positive_hits and negative_hits:
            confidence = max(0.35, confidence - 0.12)
        needs_crawl = scored_from == "url" and (
            not tokens or evidence_count == 0 or confidence < 0.58
            or bool(positive_hits and negative_hits) or 40 <= blended < 70
        )

        reasons = []
        if positive_hits:
            reasons.append("relevant cues: " + ", ".join(label for label, _ in positive_hits[:3]))
        if negative_hits:
            reasons.append("conflicting cues: " + ", ".join(label for label, _ in negative_hits[:3]))
        if semantic is not None:
            reasons.append(f"semantic reference similarity delta {semantic[0] - semantic[1]:+.2f}")
        if features.geography_hint == "non_us":
            reasons.append("geography cue: non-US country domain")
        if not reasons:
            reasons.append("page content has no clear campaign-topic terms" if scored_from == "crawl" else "URL has no clear campaign-topic terms")
        if scored_from == "crawl":
            reasons.insert(0, "page content")
        reason = "; ".join(reasons)
        return RelevanceResult(
            score=blended,
            scored_from=scored_from,
            reason=reason,
            confidence=round(confidence, 3),
            needs_crawl=needs_crawl,
            features=features,
        )
