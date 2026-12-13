import time

from atomicads.crawler import HttpResponse, SelectiveCrawler, extract_page_content


def test_html_extraction_removes_script_and_navigation():
    content = extract_page_content(
        b"<html><head><title>Home plans</title></head><body><nav>menu</nav><h1>New homes</h1><script>noise</script><p>Floor plans</p></body></html>",
        "text/html; charset=utf-8",
    )
    assert content.title == "Home plans"
    assert "New homes" in content.text
    assert "Floor plans" in content.text
    assert "menu" not in content.text
    assert "noise" not in content.text


def test_crawler_respects_robots_and_caches_success(tmp_path):
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(url)
        assert headers["User-Agent"].startswith("AtomicAdsAI/")
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {"Content-Type": "text/plain"}, b"User-agent: *\nDisallow: /private\n")
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<title>Home</title><p>Mortgage guide</p>")

    crawler = SelectiveCrawler(tmp_path / "cache.sqlite", min_interval=0, transport=transport)
    first = crawler.crawl("example.com/home/mortgage-guide")
    second = crawler.crawl("example.com/home/mortgage-guide")
    blocked = crawler.crawl("example.com/private/report")
    assert first.outcome == "crawled"
    assert first.content.title == "Home"
    assert second.cache_hit is True
    assert blocked.outcome == "skipped"
    assert blocked.reason == "robots_disallow_or_unavailable"
    assert len(calls) == 2


def test_crawler_records_http_failure_and_caches_it(tmp_path):
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        return HttpResponse(404, {"Content-Type": "text/plain"}, b"missing")

    crawler = SelectiveCrawler(tmp_path / "cache.sqlite", min_interval=0, transport=transport)
    first = crawler.crawl("example.com/missing")
    second = crawler.crawl("example.com/missing")
    assert first.outcome == "failed" and first.reason == "http_404"
    assert second.cache_hit is True
    assert len(calls) == 2


def test_crawler_enforces_one_request_per_second_for_a_domain(tmp_path):
    now = [0.0]
    request_times = []

    def clock():
        return now[0]

    def sleep(seconds):
        now[0] += seconds

    def transport(url, headers, timeout, max_bytes):
        request_times.append(now[0])
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>home buying mortgage</p>")

    crawler = SelectiveCrawler(
        tmp_path / "cache.sqlite", min_interval=1.0, transport=transport, clock=clock, sleeper=sleep
    )
    crawler.crawl("example.com/one")
    crawler.crawl("example.com/two")
    assert all(later - earlier >= 1.0 for earlier, later in zip(request_times, request_times[1:]))


def test_rate_limit_is_shared_between_crawler_instances(tmp_path):
    now = [100.0]
    request_times = []

    def clock():
        return now[0]

    def sleep(seconds):
        now[0] += seconds

    def transport(url, headers, timeout, max_bytes):
        request_times.append(now[0])
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>mortgage guide</p>")

    cache = tmp_path / "shared.sqlite"
    first = SelectiveCrawler(cache, min_interval=1, transport=transport, clock=clock, sleeper=sleep)
    second = SelectiveCrawler(cache, min_interval=1, transport=transport, clock=clock, sleeper=sleep)
    first.crawl("example.com/one")
    second.crawl("example.com/two")
    assert all(later - earlier >= 1.0 for earlier, later in zip(request_times, request_times[1:]))
    assert len(request_times) == 3  # one robots response is shared by the second instance


def test_transient_page_failure_retries_then_caches_success(tmp_path):
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        if sum(not call.endswith("/robots.txt") for call in calls) == 1:
            return HttpResponse(503, {}, b"temporarily unavailable")
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>home mortgage</p>")

    crawler = SelectiveCrawler(tmp_path / "cache.sqlite", min_interval=0, transport=transport)
    result = crawler.crawl("example.com/home")
    assert result.outcome == "crawled"
    assert crawler.request_count == 3
    assert len(calls) == 3


def test_https_redirect_checks_destination_robots_and_caches_each_hop(tmp_path):
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        if url == "https://origin.example/old-story":
            return HttpResponse(301, {"Location": "https://cdn.example/new-story"}, b"")
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<title>Home buyer</title><p>Mortgage guide</p>")

    crawler = SelectiveCrawler(tmp_path / "cache.sqlite", min_interval=0, transport=transport)
    first = crawler.crawl("origin.example/old-story")
    count = len(calls)
    second = crawler.crawl("origin.example/old-story")
    assert first.outcome == "crawled"
    assert first.content.title == "Home buyer"
    assert "https://cdn.example/robots.txt" in calls
    assert second.outcome == "crawled" and second.cache_hit is True
    assert len(calls) == count


def test_insecure_redirect_is_rejected_without_following_it(tmp_path):
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        return HttpResponse(301, {"Location": "http://other.example/page"}, b"")

    crawler = SelectiveCrawler(tmp_path / "cache.sqlite", min_interval=0, transport=transport)
    result = crawler.crawl("origin.example/story")
    assert result.outcome == "failed"
    assert result.reason == "insecure_redirect_rejected"
    assert all(not call.startswith("http://other.example") for call in calls)


def test_robots_policy_refreshes_after_ttl_for_a_long_lived_worker(tmp_path):
    now = [time.time()]
    policy = [b"User-agent: *\nAllow: /\n"]
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, policy[0])
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>mortgage home guide</p>")

    crawler = SelectiveCrawler(
        tmp_path / "cache.sqlite", min_interval=0, transport=transport,
        clock=lambda: now[0], robots_policy_ttl_seconds=10,
    )
    assert crawler.crawl("example.com/home").outcome == "crawled"
    policy[0] = b"User-agent: *\nDisallow: /private\n"
    now[0] += 11
    blocked = crawler.crawl("example.com/private/report")

    assert blocked.outcome == "skipped"
    assert calls.count("https://example.com/robots.txt") == 2
    assert "https://example.com/private/report" not in calls


def test_nearly_expired_cached_robots_policy_is_not_extended_on_worker_start(tmp_path):
    now = [time.time()]
    policy = [b"User-agent: *\nAllow: /\n"]
    robots_requests = [0]
    page_requests = []

    def transport(url, headers, timeout, max_bytes):
        if url.endswith("/robots.txt"):
            robots_requests[0] += 1
            return HttpResponse(200, {}, policy[0])
        page_requests.append(url)
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>home mortgage page</p>")

    cache_path = tmp_path / "cache.sqlite"
    first_worker = SelectiveCrawler(
        cache_path, min_interval=0, transport=transport, clock=lambda: now[0],
        robots_policy_ttl_seconds=10,
    )
    assert first_worker.crawl("example.com/public").outcome == "crawled"
    now[0] += 9

    second_worker = SelectiveCrawler(
        cache_path, min_interval=0, transport=transport, clock=lambda: now[0],
        robots_policy_ttl_seconds=10,
    )
    assert second_worker.crawl("example.com/private").outcome == "crawled"
    policy[0] = b"User-agent: *\nDisallow: /private\n"
    now[0] += 1.1  # Avoid a float-rounding edge at the exact TTL boundary.
    blocked = second_worker.crawl("example.com/private")

    assert blocked.outcome == "skipped"
    assert robots_requests[0] == 2
    assert page_requests.count("https://example.com/private") == 1


def test_updated_robots_policy_blocks_a_previously_cached_page(tmp_path):
    now = [time.time()]
    policy = [b"User-agent: *\nAllow: /article\n"]
    page_calls = []

    def transport(url, headers, timeout, max_bytes):
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, policy[0])
        page_calls.append(url)
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>mortgage home guide</p>")

    crawler = SelectiveCrawler(
        tmp_path / "cache.sqlite", min_interval=0, transport=transport,
        clock=lambda: now[0], robots_policy_ttl_seconds=10,
    )
    first = crawler.crawl("example.com/article")
    assert first.outcome == "crawled"
    policy[0] = b"User-agent: *\nDisallow: /article\n"
    now[0] += 11
    blocked = crawler.crawl("example.com/article")

    assert blocked.outcome == "skipped"
    assert blocked.content is None
    assert blocked.cache_hit is False
    assert len(page_calls) == 1


def test_expired_cached_failure_is_retried(tmp_path):
    now = [time.time()]
    page_attempts = [0]

    def transport(url, headers, timeout, max_bytes):
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        page_attempts[0] += 1
        if page_attempts[0] == 1:
            return HttpResponse(404, {}, b"missing")
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>home buyer guide</p>")

    crawler = SelectiveCrawler(
        tmp_path / "cache.sqlite", min_interval=0, transport=transport,
        clock=lambda: now[0], failure_cache_ttl_seconds=10,
    )
    assert crawler.crawl("example.com/missing").reason == "http_404"
    now[0] += 11
    retried = crawler.crawl("example.com/missing")
    cached_success = crawler.crawl("example.com/missing")

    assert retried.outcome == "crawled"
    assert cached_success.outcome == "crawled" and cached_success.cache_hit is True
    assert page_attempts[0] == 2


def test_unexpired_cached_failure_is_not_retried(tmp_path):
    page_attempts = [0]

    def transport(url, headers, timeout, max_bytes):
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {}, b"User-agent: *\nAllow: /\n")
        page_attempts[0] += 1
        return HttpResponse(404, {}, b"missing")

    crawler = SelectiveCrawler(
        tmp_path / "cache.sqlite", min_interval=0, transport=transport,
        failure_cache_ttl_seconds=60,
    )
    first = crawler.crawl("example.com/missing")
    second = crawler.crawl("example.com/missing")

    assert first.reason == second.reason == "http_404"
    assert second.cache_hit is True
    assert page_attempts[0] == 1


def test_robots_retrieval_failure_fails_closed(tmp_path):
    requested_pages = []

    def transport(url, headers, timeout, max_bytes):
        if url.endswith("/robots.txt"):
            return HttpResponse(503, {}, b"unavailable")
        requested_pages.append(url)
        return HttpResponse(200, {"Content-Type": "text/html"}, b"<p>content</p>")

    crawler = SelectiveCrawler(
        tmp_path / "cache.sqlite", min_interval=0, retries=0, transport=transport,
    )
    result = crawler.crawl("example.com/article")

    assert result.outcome == "skipped"
    assert result.reason == "robots_disallow_or_unavailable"
    assert requested_pages == []
