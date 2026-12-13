"""Canonical URL handling and assignment target matching rules."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class CanonicalURL:
    """Comparison form of a URL; the original input string is kept elsewhere."""

    domain: str
    path: str


def canonicalize_url(value: str) -> CanonicalURL:
    """Normalize host casing and remove scheme, query and fragment.

    Paths remain case-sensitive, as web servers may distinguish path casing.
    Path case and trailing slashes remain significant. This value is for
    matching only; emitted URLs should retain their exact source spelling.
    """
    raw = value.strip()
    if not raw:
        raise ValueError("URL cannot be blank")
    parts = urlsplit(raw if "://" in raw else f"//{raw}")
    domain = (parts.hostname or "").lower().rstrip(".")
    if not domain:
        raise ValueError(f"URL has no valid domain: {value!r}")
    path = parts.path or ""
    return CanonicalURL(domain=domain, path=path)


def target_matches(target: str, url: str) -> bool:
    """Apply the assignment rule: exact path or path-prefix ending at `/`.

    A domain target matches the site root and its pages. Subdomains remain
    distinct because domains must be equal.
    """
    target_parts = canonicalize_url(target)
    url_parts = canonicalize_url(url)
    if target_parts.domain != url_parts.domain:
        return False
    target_path = target_parts.path
    url_path = url_parts.path
    if target_path in ("", "/"):
        return True
    boundary = "" if target_path.endswith("/") else "/"
    return url_path == target_path or url_path.startswith(target_path + boundary)


def most_specific_match(targets: list[str], url: str) -> str | None:
    """Return the longest matching original target, as required by the brief."""
    matches = [target for target in targets if target_matches(target, url)]
    return max(matches, key=lambda item: len(canonicalize_url(item).path), default=None)

