"""Selective, cached and robots-aware HTTP crawling using the standard library."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

from atomicads.data.urls import canonicalize_url

LOGGER = logging.getLogger(__name__)
USER_AGENT = "AtomicAdsAI/0.1 (contextual advertising research; polite crawler)"
_DROP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form"}


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes
    error: str | None = None


@dataclass(frozen=True)
class PageContent:
    title: str
    text: str


@dataclass(frozen=True)
class CrawlResult:
    url: str
    outcome: str
    status_code: int | None
    content: PageContent | None
    reason: str
    cache_hit: bool


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def urllib_transport(url: str, headers: Mapping[str, str], timeout: float, max_bytes: int) -> HttpResponse:
    """Fetch one HTTP response without automatically following redirects."""
    request = Request(url, headers=dict(headers))
    opener = build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(max_bytes + 1)
            response_headers = dict(response.headers.items())
            if len(body) > max_bytes:
                return HttpResponse(response.status, response_headers, b"", "response_too_large")
            return HttpResponse(response.status, response_headers, body)
    except HTTPError as exc:
        body = exc.read(max_bytes + 1)
        if len(body) > max_bytes:
            body = b""
        return HttpResponse(exc.code, dict(exc.headers.items()), body)
    except (URLError, TimeoutError, OSError) as exc:
        return HttpResponse(0, {}, b"", type(exc).__name__)


class _TextExtractor(HTMLParser):
    """Extract visible text while dropping common boilerplate elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.drop_depth = 0
        self.title_depth = 0
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _DROP_TAGS:
            self.drop_depth += 1
        elif tag == "title":
            self.title_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in _DROP_TAGS and self.drop_depth:
            self.drop_depth -= 1
        elif tag == "title" and self.title_depth:
            self.title_depth -= 1
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3"}:
            self.text_parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self.drop_depth:
            return
        clean = " ".join(data.split())
        if clean:
            if self.title_depth:
                self.title_parts.append(clean)
            self.text_parts.append(clean)


def extract_page_content(body: bytes, content_type: str) -> PageContent:
    """Decode HTML/text and remove scripts, navigation, and other boilerplate."""
    charset = "utf-8"
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")
        if key.lower() == "charset" and value.strip('"'):
            charset = value.strip('"')
    text = body.decode(charset, errors="replace")
    if "html" not in content_type.lower():
        return PageContent(title="", text=" ".join(text.split()))
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    return PageContent(title=" ".join(parser.title_parts), text=" ".join(parser.text_parts))


class SelectiveCrawler:
    """Persistent response cache, per-domain rate limiter, and robots gate.

    The caller is responsible for passing only URLs selected by the relevance
    engine's uncertainty rule. Redirects are recorded rather than followed, so
    a redirect cannot silently bypass a destination domain's robots policy.
    """

    def __init__(
        self,
        cache_path: str | Path = "data/cache/http.sqlite3",
        *,
        user_agent: str = USER_AGENT,
        min_interval: float = 1.0,
        timeout: float = 12.0,
        max_bytes: int = 1_500_000,
        retries: int = 2,
        max_redirects: int = 3,
        robots_policy_ttl_seconds: float = 24 * 60 * 60,
        failure_cache_ttl_seconds: float = 60 * 60,
        transport: Callable[[str, Mapping[str, str], float, int], HttpResponse] = urllib_transport,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.retries = retries
        self.max_redirects = max_redirects
        self.robots_policy_ttl_seconds = robots_policy_ttl_seconds
        self.failure_cache_ttl_seconds = failure_cache_ttl_seconds
        self.transport = transport
        self.clock = clock
        self.sleeper = sleeper
        self.robots: dict[str, RobotFileParser | None] = {}
        self.robots_loaded_at: dict[str, float] = {}
        self.cache_fetched_at: dict[str, float] = {}
        self.request_count = 0
        self.cache_keys_used: set[str] = set()
        self.rate_limit_domains_used: set[str] = set()
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS responses (cache_key TEXT PRIMARY KEY, url TEXT NOT NULL, status INTEGER NOT NULL, headers TEXT NOT NULL, body BLOB NOT NULL, error TEXT, fetched_at TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS domain_rate_limits (domain TEXT PRIMARY KEY, next_allowed REAL NOT NULL)")

    def _connect(self):
        return sqlite3.connect(self.cache_path)

    @staticmethod
    def _is_failure(response: HttpResponse) -> bool:
        """Return whether a response represents a failed fetch worth expiring."""
        return bool(response.error) or response.status == 0 or response.status >= 400

    def _cache_get(self, key: str, max_age_seconds: float | None = None) -> HttpResponse | None:
        self.cache_keys_used.add(key)
        with self._connect() as db:
            row = db.execute("SELECT status, headers, body, error, fetched_at FROM responses WHERE cache_key=?", (key,)).fetchone()
        if row is None:
            return None
        response = HttpResponse(row[0], json.loads(row[1]), row[2], row[3])
        fetched = datetime.fromisoformat(row[4])
        fetched_at = fetched.timestamp()
        self.cache_fetched_at[key] = fetched_at
        age = max(0.0, self.clock() - fetched_at)
        ttl = max_age_seconds
        if self._is_failure(response):
            ttl = self.failure_cache_ttl_seconds if ttl is None else min(ttl, self.failure_cache_ttl_seconds)
        if ttl is not None and age >= ttl:
            return None
        return response

    def _cache_put(self, key: str, url: str, response: HttpResponse) -> None:
        self.cache_keys_used.add(key)
        self.cache_fetched_at[key] = self.clock()
        with self._connect() as db:
            db.execute(
                "INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(cache_key) DO UPDATE SET url=excluded.url, status=excluded.status, "
                "headers=excluded.headers, body=excluded.body, error=excluded.error, fetched_at=excluded.fetched_at",
                (key, url, response.status, json.dumps(dict(response.headers)), response.body,
                 response.error, datetime.fromtimestamp(self.clock(), timezone.utc).isoformat()),
            )

    def _wait_for_domain(self, domain: str) -> None:
        self.rate_limit_domains_used.add(domain)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            row = db.execute("SELECT next_allowed FROM domain_rate_limits WHERE domain=?", (domain,)).fetchone()
            request_at = max(now, row[0] if row else now)
            db.execute(
                "INSERT INTO domain_rate_limits(domain, next_allowed) VALUES (?, ?) "
                "ON CONFLICT(domain) DO UPDATE SET next_allowed=excluded.next_allowed",
                (domain, request_at + self.min_interval),
            )
            db.commit()
        delay = request_at - now
        if delay > 0:
            self.sleeper(delay)

    def export_cache_snapshot(self, destination: str | Path) -> Path:
        """Write only cache entries touched by this run to a portable SQLite file."""
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        with closing(self._connect()) as source, closing(sqlite3.connect(temporary)) as snapshot:
            snapshot.execute("CREATE TABLE responses (cache_key TEXT PRIMARY KEY, url TEXT NOT NULL, status INTEGER NOT NULL, headers TEXT NOT NULL, body BLOB NOT NULL, error TEXT, fetched_at TEXT NOT NULL)")
            snapshot.execute("CREATE TABLE domain_rate_limits (domain TEXT PRIMARY KEY, next_allowed REAL NOT NULL)")
            keys = sorted(self.cache_keys_used)
            for offset in range(0, len(keys), 500):
                subset = keys[offset:offset + 500]
                if not subset:
                    continue
                marks = ",".join("?" for _ in subset)
                rows = source.execute(
                    f"SELECT cache_key, url, status, headers, body, error, fetched_at FROM responses WHERE cache_key IN ({marks})",
                    subset,
                ).fetchall()
                snapshot.executemany("INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            domains = sorted(self.rate_limit_domains_used)
            if domains:
                marks = ",".join("?" for _ in domains)
                rate_rows = source.execute(
                    f"SELECT domain, next_allowed FROM domain_rate_limits WHERE domain IN ({marks})",
                    domains,
                ).fetchall()
                snapshot.executemany("INSERT INTO domain_rate_limits VALUES (?, ?)", rate_rows)
            snapshot.commit()
        temporary.replace(output)
        return output

    def _request(self, url: str, domain: str) -> HttpResponse:
        retryable = {0, 429, 500, 502, 503, 504}
        for attempt in range(self.retries + 1):
            self._wait_for_domain(domain)
            self.request_count += 1
            try:
                response = self.transport(url, {"User-Agent": self.user_agent, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1"}, self.timeout, self.max_bytes)
            except Exception as exc:  # A transport adapter must not turn policy errors into permission.
                response = HttpResponse(0, {}, b"", f"transport_error:{type(exc).__name__}")
                LOGGER.warning("HTTP request failed for %s (%s)", url, type(exc).__name__)
            if response.status not in retryable or attempt == self.retries:
                return response
            self.sleeper(min(2 ** attempt, 8))
        raise RuntimeError("unreachable retry loop")

    def _robots_allowed(self, domain: str, scheme: str, path: str) -> bool:
        loaded_at = self.robots_loaded_at.get(domain)
        policy_is_stale = loaded_at is None or self.clock() - loaded_at >= self.robots_policy_ttl_seconds
        if policy_is_stale:
            key = f"robots::{domain}"
            url = f"{scheme}://{domain}/robots.txt"
            response = self._cache_get(key, max_age_seconds=self.robots_policy_ttl_seconds)
            if response is None:
                response = self._request(url, domain)
                self._cache_put(key, url, response)
            parser: RobotFileParser | None = None
            if 200 <= response.status < 300 and response.error is None:
                parser = RobotFileParser(url)
                parser.parse(response.body.decode("utf-8", errors="replace").splitlines())
            self.robots[domain] = parser
            self.robots_loaded_at[domain] = self.cache_fetched_at.get(key, self.clock())
        parser = self.robots[domain]
        return parser.can_fetch(self.user_agent, f"{scheme}://{domain}{path}") if parser else False

    def crawl(self, url: str) -> CrawlResult:
        """Fetch once, following only HTTPS redirects after checking destination robots."""
        parsed = canonicalize_url(url)
        current_url = f"https://{parsed.domain}{parsed.path or '/'}"
        seen: set[str] = set()
        any_cache_hit = False
        for hop in range(self.max_redirects + 1):
            current = urlsplit(current_url)
            current_parts = canonicalize_url(current_url)
            if current.scheme != "https":
                return CrawlResult(url, "failed", None, None, "insecure_redirect_rejected", any_cache_hit)
            cache_key = f"page::{current_parts.domain}{current_parts.path}"
            cache_id = f"{current_parts.domain}{current_parts.path}"
            if cache_id in seen:
                return CrawlResult(url, "failed", None, None, "redirect_loop", any_cache_hit)
            seen.add(cache_id)
            # Robots policy is checked on every page access, including cache hits.
            # A cached page never grants permission to serve content after a policy change.
            if not self._robots_allowed(current_parts.domain, current.scheme, current_parts.path or "/"):
                return CrawlResult(url, "skipped", None, None, "robots_disallow_or_unavailable", any_cache_hit)
            response = self._cache_get(cache_key)
            if response is not None:
                any_cache_hit = True
            else:
                response = self._request(current_url, current_parts.domain)
                self._cache_put(cache_key, current_url, response)
            if 300 <= response.status < 400 and response.error is None:
                location = next((value for key, value in response.headers.items() if key.lower() == "location"), None)
                if not location:
                    return CrawlResult(url, "failed", response.status, None, "redirect_without_location", any_cache_hit)
                if hop >= self.max_redirects:
                    return CrawlResult(url, "failed", response.status, None, "redirect_limit_exceeded", any_cache_hit)
                destination = urljoin(current_url, location)
                dest_parts = urlsplit(destination)
                if dest_parts.scheme.lower() != "https" or not dest_parts.hostname:
                    return CrawlResult(url, "failed", response.status, None, "insecure_redirect_rejected", any_cache_hit)
                current_url = destination
                continue
            result = self._result(url, response, any_cache_hit)
            return result
        return CrawlResult(url, "failed", None, None, "redirect_limit_exceeded", any_cache_hit)

    def _result(self, url: str, response: HttpResponse, cache_hit: bool) -> CrawlResult:
        if response.error:
            return CrawlResult(url, "failed", response.status or None, None, response.error, cache_hit)
        if 300 <= response.status < 400:
            return CrawlResult(url, "failed", response.status, None, "redirect_not_followed", cache_hit)
        if not 200 <= response.status < 300:
            return CrawlResult(url, "failed", response.status, None, f"http_{response.status}", cache_hit)
        content_type = next((v for k, v in response.headers.items() if k.lower() == "content-type"), "")
        if not any(kind in content_type.lower() for kind in ("text/html", "application/xhtml+xml", "text/plain")):
            return CrawlResult(url, "failed", response.status, None, "unsupported_content_type", cache_hit)
        try:
            content = extract_page_content(response.body, content_type)
        except (LookupError, UnicodeError) as exc:
            return CrawlResult(url, "failed", response.status, None, f"decode_error:{type(exc).__name__}", cache_hit)
        if not content.text.strip():
            return CrawlResult(url, "failed", response.status, None, "empty_extracted_content", cache_hit)
        return CrawlResult(url, "crawled", response.status, content, "content_extracted", cache_hit)
