# AtomicAds AI architecture

## Data flow

```text
Private assignment CSVs
        |
        v
Strict validation and source hashes
        |
        v
Canonical URL matching and feature extraction
        |
        v
URL-first keyword + TF-IDF relevance score
        |
        +---- uncertain URLs ----> robots-gated crawler and SQLite cache
        |                                  |
        +<---- content score or honest URL fallback
        |
        v
Match audit + missed-inventory discovery
        |
        v
Traffic-weighted Add / Remove proposals
        |
        +----> agent execution log + run manifest
        +----> Streamlit review and append-only human-feedback SQLite
```

## Modules

- `atomicads.data.io` reads the three original CSVs without rewriting them. It validates exact headers, field counts, UTF-8, nonblank URLs, and nonnegative integer `sampled_count` values.
- `atomicads.data.urls` creates comparison-only domain/path values and implements exact-domain, slash-boundary matching. `most_specific_match` chooses the longest matching target while emitted input URLs remain unchanged.
- `atomicads.data.features` parses URL host/path structure, splits slugs, expands a small set of common compounds, and flags likely dates, IDs, file extensions, and country-code geography hints. Page/section/site scope is a structural heuristic.
- `atomicads.scoring` combines explicit positive and conflicting keyword evidence with cosine similarity against a compact local TF-IDF reference set. It returns a 0-100 integer, evidence reason, heuristic confidence, and uncertainty flag. The optional Sentence Transformer is local and disabled by default. No score is a calibrated probability.
- `atomicads.crawl_selection` selects only uncertain unique URLs, ranks using aggregated `sampled_count`, and reserves part of the crawl cap for both match and miss logs.
- `atomicads.crawler` checks robots policy before a page-cache lookup, refreshes policies after the configured TTL, fails closed on unavailable policy, and shares a SQLite one-request-per-second-per-domain limiter across processes using the same cache. It retries transient failures, uses a descriptive user agent, limits response size, follows checked HTTPS redirects, stores responses, and expires failures. A run can export a cache snapshot containing only touched keys.
- `atomicads.investigation` groups matched pages by their longest target, creates score-band audits, and ranks missed URLs for review. `atomicads.recommendations` creates conservative site, section, and page proposals using traffic-weighted support and `sampled_count` totals.
- `atomicads.agent_workflow` runs a fixed typed Python workflow: Orchestrator, Relevance, Research, Audit, Discovery, Recommendation, Learning, and Human Approval. It calls the project's deterministic tools and records structured events; it does not call an LLM or train a model. The Learning step summarizes evaluation state and asks for human-reviewed labels before future calibration. In a pipeline run, the agent log reuses the already-scored pages and crawl results, so it does not create a second set of outputs.
- `atomicads.feedback` writes immutable review decisions to SQLite. A unique key prevents a second decision from silently replacing the first decision for the same proposal/run. Reviewer decisions can be exported and summarized in Model Evaluation, but they are not URL-level relevance labels and do not update the scorer.
- `atomicads.cost_model` computes transparent, assumption-based monthly estimates and traffic sensitivity. Its inputs include the measured local unique-URL throughput, a conservative planning fraction, hosting, disk/log retention, crawl rate/frequency, network, and optional API token rates. API rates are unset by default.
- `app.py` implements the nine Streamlit screens. It displays the current run ID and serves its output CSVs and reports from the same manifest. Human-review history persists across app restarts; uploaded assignment files are copied to a temporary directory for processing and are never edited.

## Run provenance and reproducibility

`run_pipeline` creates a UTC timestamped run ID. The manifest records source basenames, sizes and SHA-256 hashes; scoring/crawl configuration; and hashes for the scored CSVs, recommendation CSV, analysis, crawl log and summary, cost estimate, agent trace, and any run-scoped cache snapshot. The output CSV columns stay exactly aligned with the assignment specification; their file hashes bind them to the run.

An offline run is reproducible from the same inputs and deterministic model configuration. Crawl-enriched results also depend on selected public page content and robots policies. The snapshot makes the fetched bytes available for audit/replay, but policy and cache TTLs remain in effect, and external content can change.

## Evaluation and operating limits

Precision, recall, F1, false-positive and false-negative examples are computed only from a separate reviewed URL-label file. Without labels, the report provides score distributions, URL/content score differences, potential keyword traps, crawl provenance, and recommendation evidence; it does not report accuracy. Proposal approvals/rejections are evaluated separately as recommendation feedback.

The project currently loads datasets in memory and has only been exercised on the supplied 20,000 URL rows. The 100-million-bid-request cost model assumes upstream aggregation and 5% URL cardinality, but does not establish production memory fit, latency, concurrency, or recommendation quality. Streaming/partitioned ingestion and representative scale benchmarks are required before operational use.

## Privacy and packaging

Original assignment inputs and the assignment PDF remain outside the repository. The package builder includes the required derived submission files and only report/cache artifacts named in the authoritative run manifest. It excludes real `.env` files, original inputs, Python environments, transient files, and unrelated cache data. Derived URLs, reports, reviewer history, and crawled public page text still require private handling.
