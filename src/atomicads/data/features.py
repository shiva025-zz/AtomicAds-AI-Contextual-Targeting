"""Meaningful, deterministic features extracted from URL structure."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import unquote

from atomicads.data.urls import canonicalize_url

_TOKEN_RE = re.compile(r"[a-z]+|\d+", re.IGNORECASE)
_DATE_RE = re.compile(r"^(?:19|20)\d{2}$")
_HASH_RE = re.compile(r"^[a-f0-9]{8,}$", re.IGNORECASE)
_EXTENSIONS = {
    "html", "htm", "php", "asp", "aspx", "jsp", "pdf", "amp", "json",
    "xml", "jpg", "jpeg", "png", "gif", "webp", "mp4", "m3u8",
}

# Expand only common, high-confidence editorial shorthand. These are lexical
# features, not relevance judgments; scoring will be implemented in Phase 3.
_EXPANSIONS = {
    "reno": ("renovation",),
    "renos": ("renovation",),
    "remodel": ("renovation",),
    "remodeling": ("renovation",),
    "remodelling": ("renovation",),
    "decor": ("decor",),
    "diy": ("do", "it", "yourself"),
    "realestate": ("real", "estate"),
    "realestateforsale": ("real", "estate", "for", "sale"),
    "realestateandhomessearch": ("real", "estate", "homes", "search"),
    "realestateandhomes": ("real", "estate", "homes"),
    "houseforsale": ("house", "for", "sale"),
    "homesforsale": ("homes", "for", "sale"),
    "homebuying": ("home", "buying"),
    "newhomes": ("new", "homes"),
    "floorplans": ("floor", "plans"),
    "realtor": ("real", "estate", "agent"),
    "realtors": ("real", "estate", "agent"),
    "mortgage": ("mortgage",),
}


@dataclass(frozen=True)
class URLFeatures:
    """Structured URL evidence, independent of the original URL string."""

    url: str
    domain: str
    geography_hint: str
    path_segments: tuple[str, ...]
    tokens: tuple[str, ...]
    path_depth: int
    has_date: bool
    has_opaque_identifier: bool
    file_extension: str | None
    inferred_level: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        result = asdict(self)
        result["path_segments"] = list(self.path_segments)
        result["tokens"] = list(self.tokens)
        return result


def _is_opaque(segment: str) -> bool:
    """Recognize ID-like path chunks without assuming all numbers are IDs."""
    if segment.isdigit():
        return len(segment) >= 5
    compact = re.sub(r"[^a-z0-9]", "", segment.lower())
    return len(compact) >= 6 and any(c.isdigit() for c in compact) and any(c.isalpha() for c in compact)


def _segment_tokens(segment: str) -> list[str]:
    decoded = unquote(segment).lower()
    raw_tokens = _TOKEN_RE.findall(decoded)
    tokens: list[str] = []
    for token in raw_tokens:
        if token.isdigit() or _DATE_RE.fullmatch(token) or _HASH_RE.fullmatch(token):
            continue
        if token in _EXPANSIONS:
            tokens.extend(_EXPANSIONS[token])
        else:
            tokens.append(token)
    return tokens


def extract_url_features(url: str) -> URLFeatures:
    """Parse a URL into content-bearing path tokens and structural signals.

    Site host labels are kept as the domain feature and are deliberately not
    mixed into content tokens: a publisher brand is weak evidence of article
    topic. The source URL remains untouched in the ``url`` field.
    """
    parsed = canonicalize_url(url)
    country_suffixes = (".co.uk", ".org.uk", ".ac.uk", ".com.au", ".net.au")
    country_tlds = {"ca", "ie", "au", "nz", "de", "fr", "in", "uk", "jp", "sg", "za", "mx", "br"}
    if parsed.domain.endswith(country_suffixes):
        geography_hint = "non_us"
    else:
        suffix = parsed.domain.rsplit(".", 1)[-1]
        geography_hint = "us" if suffix == "us" else "non_us" if suffix in country_tlds else "unknown"
    if any(part in {"us", "usa", "united-states"} for part in parsed.path.lower().split("/")):
        geography_hint = "us"
    raw_segments = [unquote(part) for part in parsed.path.split("/") if part]
    extension: str | None = None
    if raw_segments and "." in raw_segments[-1]:
        candidate = raw_segments[-1].rsplit(".", 1)[-1].lower()
        if candidate in _EXTENSIONS:
            extension = candidate
            raw_segments[-1] = raw_segments[-1].rsplit(".", 1)[0]

    has_date = any(_DATE_RE.fullmatch(token) for seg in raw_segments for token in _TOKEN_RE.findall(seg))
    has_opaque = any(_is_opaque(seg) for seg in raw_segments)
    tokens = tuple(token for segment in raw_segments for token in _segment_tokens(segment))
    segments = tuple(raw_segments)
    depth = len(segments)

    if depth == 0:
        level = "site"
    elif depth >= 3 or has_date or has_opaque or extension is not None:
        level = "page"
    else:
        level = "section"

    return URLFeatures(
        url=url,
        domain=parsed.domain,
        geography_hint=geography_hint,
        path_segments=segments,
        tokens=tokens,
        path_depth=depth,
        has_date=has_date,
        has_opaque_identifier=has_opaque,
        file_extension=extension,
        inferred_level=level,
    )

