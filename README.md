# AtomicAds AI

AtomicAds AI is a local, explainable contextual-targeting feedback loop for the AtomicAds.ai internship assignment. It scores URL inventory, selectively researches uncertain pages, audits existing matches, discovers missed opportunities, and creates traffic-weighted target-list proposals for human review.

## Project status

The repository contains the existing Python pipeline, a nine-screen Streamlit dashboard, deterministic tool-based agent workflow, crawler, output reports, tests, and the assignment-format submission files. This is a local batch demonstrator, not a production bid-request serving system. Human relevance labels are not supplied, so the project makes no accuracy or calibration claim.

The authoritative generated run is identified by `reports/run_manifest.json`. It records the run ID, UTC start time, configuration, source input SHA-256 hashes, and hashes for output and report files. The run ID and input hashes are also included in the analysis and agent reports. The scored CSV schemas remain exactly as required by the assignment.

## Privacy

Keep the original `target_list.csv`, `match_log.csv`, `miss_log.csv`, and assignment PDF in a private folder. They are not included in the submission archive. Generated CSVs, reports, reviewer decisions, and crawl cache contain URL-derived or external content and should also be treated as private. `.gitignore` excludes local inputs, unrelated caches, feedback databases, environments, and secrets. The final private submission ZIP includes the run-scoped cache snapshot needed to audit the crawl-enriched sample; it is not staged in the GitHub repository. A checkout without that optional snapshot can still display the verified saved scores, but cannot replay the fetched page content.

## Run locally on Windows

From the repository root in PowerShell, create an isolated Python 3.11 environment and install the pinned project dependencies. These commands use the Windows `py` launcher and the explicit environment interpreter; they do not rely on the `python` command alias.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

If Python 3.11 is managed by `uv` and `py -3.11` cannot find it, use this alternative for the first command (do not run both environment-creation commands):

```powershell
$python311 = (uv python find 3.11)
& $python311 -m venv .venv
```

Keep the same PowerShell session open for the commands below, or repeat the `$py` and `$env:PYTHONPATH` assignments when opening a new terminal. Inspect and validate the inputs without changing them:

```powershell
& $py -m atomicads.cli profile `
  --targets "C:\private-assignment-data\target_list.csv" `
  --matches "C:\private-assignment-data\match_log.csv" `
  --misses "C:\private-assignment-data\miss_log.csv"
```

Run the reproducible offline pipeline:

```powershell
& $py -m atomicads.cli run `
  --targets "C:\private-assignment-data\target_list.csv" `
  --matches "C:\private-assignment-data\match_log.csv" `
  --misses "C:\private-assignment-data\miss_log.csv" `
  --output-dir outputs --report-dir reports --crawl-limit 0
```

The `run` command replaces generated files in the selected output and report folders. Use new folders for experiments if you want to preserve the packaged authoritative run:

```powershell
& $py -m atomicads.cli run `
  --targets "C:\private-assignment-data\target_list.csv" `
  --matches "C:\private-assignment-data\match_log.csv" `
  --misses "C:\private-assignment-data\miss_log.csv" `
  --output-dir .\scratch\outputs --report-dir .\scratch\reports --crawl-limit 0
```

To enable selective web crawling, explicitly provide a crawl budget, for example `--crawl-limit 10`. Only uncertain URLs are eligible. The crawler checks robots rules before reading cached page bodies, fails closed if robots policy cannot be verified, shares a one-request-per-second-per-domain SQLite limiter, caches successes, expires failures, and records outcomes. Public pages and robots rules can change, so crawl-enriched reproduction depends on the run-scoped cache snapshot and its policy freshness metadata.

The run produces:

- `outputs/scored_matches.csv` with `url,score,scored_from,reason,matched_target`
- `outputs/scored_misses.csv` with `url,score,scored_from,reason`
- `outputs/recommendations.csv` with `target,action,level,score,url_count,sampled_count,reason`
- `reports/inventory_analysis.json`, `agent_run.json`, `crawl_log.csv`, `crawl_summary.json`, `cost_estimate.json`, `output_validation.json`, `offline_reproducibility.json`, `pdf_validation.json`, and `run_manifest.json`
- `reports/crawl_cache.sqlite3` only when a crawl-enabled run needs an audit/replay snapshot

## Scoring and recommendations

Matching normalizes host names for comparison, requires exact domains, and uses slash-boundary path prefixes. Original URL strings and input row order are preserved. When multiple targets match, the longest path target is selected.

The default URL-first baseline combines explicit positive and conflicting keyword cues with cosine similarity from a compact local TF-IDF reference set. Scores are integers from 0 to 100 with a readable reason. Review-band, conflicting, and low-evidence URLs are eligible for crawling. The optional Sentence Transformer scorer runs locally and is disabled by default. Scores and confidence are heuristics, not probabilities.

Optional local Sentence Transformer support is declared in the `semantic` extra in `pyproject.toml`; it is disabled and was not installed for the validated run. Its first use may download model weights. No hosted or paid LLM API is part of the default workflow.

The audit groups matches under their most-specific target. Miss discovery surfaces URL scores of 40 or higher. Recommendations use `sampled_count` to aggregate and rank traffic at site, section, and page scope. The assignment CSV supports only Add and Remove proposals. Recommendations are evidence-based review candidates; no code path applies them to the original target list. The current saved run has no proposals because its conservative confidence gates were not met.

## Human review and agents

The fixed agent workflow runs Orchestrator, Relevance, Research, Audit, Discovery, Recommendation, Learning, and Human Approval steps. This is a deterministic Python tool workflow; there is no LLM call or model training. The Learning Agent summarizes the current evaluation state and explicitly requests reviewed labels before any calibration or training. The final pipeline agent report reuses the same scores and crawl results as the CSV outputs.

Approve/reject decisions are stored append-only in the local SQLite file `data/reviewer_feedback.sqlite3`. Each record contains run and recommendation IDs, target, proposed action, reviewer ID, decision, UTC timestamp, and optional notes. A second decision for the same proposal in the same run is rejected rather than overwriting history. The Recommendation Manager exports the history; Model Evaluation summarizes those decisions as recommendation feedback. They are not URL relevance labels and do not train or calibrate the scorer.

Run the dashboard:

```powershell
& $py -m pip install -r requirements.txt
& $py -m streamlit run app.py
```

The dashboard includes Overview, URL Explorer, Match Audit, Miss Discovery, AI Agent Control Center, Recommendation Manager, Model Evaluation, Monitoring, and Reports. All generated downloads shown for a run correspond to its manifest. The dashboard reads uploaded source files and never edits them.

## Tests, evaluation, and cost

Run the complete test suite with the project environment:

```powershell
& $py -m pytest -q
```

Robots, retries, rate limits, and live HTTP outcomes are tested with mocked transports; mocked tests alone do not prove live compliance. Precision, recall, F1, and calibration are reported only when a separate manually reviewed URL-label file is provided. `data/validation/labels_template.csv` is empty and contains no invented examples.

`reports/cost_estimate.json` keeps the measured local pipeline runtime separate from an assumption-based monthly estimate for 100 million bid requests, split 20% matched and 80% missed. It states URL cardinality, CPU and memory, crawl frequency, storage, logging, network, and optional API assumptions, with traffic sensitivity. Cloud prices are reference values, not measured invoices. The current in-memory batch implementation has not been validated at production scale; its memory fit for millions of unique URLs is an explicit limitation.

## Submission files

Render the run-specific two-page-or-shorter technical write-up and build the manifest-verified archive after a final pipeline run:

```powershell
& $py scripts/check_reproducibility.py `
  --targets "C:\private-assignment-data\target_list.csv" `
  --matches "C:\private-assignment-data\match_log.csv" `
  --misses "C:\private-assignment-data\miss_log.csv" `
  --reference-run-id "<run-id-from-reports/run_manifest.json>"
& $py scripts/validate_outputs.py `
  --targets "C:\private-assignment-data\target_list.csv" `
  --matches "C:\private-assignment-data\match_log.csv" `
  --misses "C:\private-assignment-data\miss_log.csv"
& $py scripts/render_submission.py
& $py scripts/package_submission.py
```

The PDF page count is checked programmatically by the renderer. The package script checks manifest hashes and ZIP integrity, and excludes original assignment inputs, the assignment PDF, `.env`, virtual environments, and unrelated cache data. The final archive is `dist/AtomicAdsAI_Final_Submission.zip`.

See [docs/architecture.md](docs/architecture.md) for module and data-flow details. Treat the final ZIP as a private submission artifact because it contains generated URL-level results.
