"""Command-line entry point for Phase 1 input validation and profiling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atomicads.data.io import InputValidationError, load_dataset
from atomicads.evaluation import LabelValidationError, read_labels
from atomicads.data.profile import profile_dataset
from atomicads.crawl_selection import select_uncertain_candidates, select_uncertain_urls
from atomicads.crawler import SelectiveCrawler
from atomicads.investigation import evaluate_inventory, score_inventory
from atomicads.recommendations import build_recommendations, write_recommendations
from atomicads.pipeline import run_pipeline
from atomicads.agent_workflow import run_agent_workflow, save_agent_run
from atomicads.scoring import URLRelevanceScorer
from atomicads.scored_output import write_scored_outputs
from atomicads.embeddings import SentenceTransformerSemanticScorer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atomicads", description="AtomicAds data tools")
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="validate and profile assignment CSV inputs")
    profile.add_argument("--targets", required=True, type=Path)
    profile.add_argument("--matches", required=True, type=Path)
    profile.add_argument("--misses", required=True, type=Path)
    profile.add_argument("--output", type=Path, help="optional JSON report path")
    analyze = commands.add_parser("analyze", help="score and summarize match precision and missed inventory")
    analyze.add_argument("--targets", required=True, type=Path)
    analyze.add_argument("--matches", required=True, type=Path)
    analyze.add_argument("--misses", required=True, type=Path)
    analyze.add_argument("--output", type=Path, help="optional private JSON report path")
    analyze.add_argument("--semantic-model", help="optional local Sentence Transformer model name")
    recommend = commands.add_parser("recommend", help="generate assignment-format add/remove proposals")
    recommend.add_argument("--targets", required=True, type=Path)
    recommend.add_argument("--matches", required=True, type=Path)
    recommend.add_argument("--misses", required=True, type=Path)
    recommend.add_argument("--output", type=Path, required=True)
    recommend.add_argument("--semantic-model", help="optional local Sentence Transformer model name")
    run = commands.add_parser("run", help="run scoring, optional crawl, audit and recommendations in one pass")
    run.add_argument("--targets", required=True, type=Path)
    run.add_argument("--matches", required=True, type=Path)
    run.add_argument("--misses", required=True, type=Path)
    run.add_argument("--output-dir", type=Path, default=Path("outputs"))
    run.add_argument("--report-dir", type=Path, default=Path("reports"))
    run.add_argument("--crawl-limit", type=int, default=0, help="uncertain URLs to crawl; 0 keeps the run offline")
    run.add_argument("--cache", type=Path, default=Path("data/cache/http.sqlite3"))
    run.add_argument("--labels", type=Path, help="optional human-reviewed labels CSV")
    run.add_argument("--semantic-model", help="optional local Sentence Transformer model name")
    agents = commands.add_parser("agents", help="run the auditable tool-based agent workflow")
    agents.add_argument("--targets", required=True, type=Path)
    agents.add_argument("--matches", required=True, type=Path)
    agents.add_argument("--misses", required=True, type=Path)
    agents.add_argument("--output", type=Path, default=Path("reports/agent_run.json"))
    agents.add_argument("--crawl-limit", type=int, default=0)
    agents.add_argument("--cache", type=Path, default=Path("data/cache/http.sqlite3"))
    agents.add_argument("--semantic-model", help="optional local Sentence Transformer model name")
    score = commands.add_parser("score", help="score match and miss URLs and write assignment CSVs")
    score.add_argument("--targets", required=True, type=Path)
    score.add_argument("--matches", required=True, type=Path)
    score.add_argument("--misses", required=True, type=Path)
    score.add_argument("--output-dir", required=True, type=Path)
    score.add_argument("--crawl", action="store_true", help="crawl only URLs marked uncertain by the URL scorer")
    score.add_argument("--crawl-limit", type=int, default=50, help="maximum uncertain URLs to crawl (default: 50)")
    score.add_argument("--cache", type=Path, default=Path("data/cache/http.sqlite3"))
    score.add_argument("--semantic-model", help="optional local Sentence Transformer model name")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        dataset = load_dataset(args.targets, args.matches, args.misses)
        scorer = _make_scorer(getattr(args, "semantic_model", None))
        if args.command == "agents":
            crawler = SelectiveCrawler(args.cache) if args.crawl_limit > 0 else None
            state = run_agent_workflow(dataset, crawl_limit=args.crawl_limit, crawler=crawler, scorer=scorer)
            output = save_agent_run(state, args.output)
            print(json.dumps({"status": state.status, "events": len(state.events), "recommendations": len(state.recommendations), "output": str(output), "live_target_list_modified": False}, indent=2))
            return 0 if state.status != "failed" else 1
        elif args.command == "run":
            crawler = SelectiveCrawler(args.cache) if args.crawl_limit > 0 else None
            labels = read_labels(args.labels) if args.labels else None
            result = run_pipeline(
                dataset,
                args.output_dir,
                args.report_dir,
                crawl_limit=args.crawl_limit,
                crawler=crawler,
                labels=labels,
                scorer=scorer,
                input_files={"target_list": args.targets, "match_log": args.matches, "miss_log": args.misses},
            )
            print(json.dumps(result, indent=2))
            return 0
        elif args.command == "profile":
            report = profile_dataset(dataset)
        elif args.command == "analyze":
            matches, misses = score_inventory(dataset, scorer)
            report = evaluate_inventory(matches, misses)
        elif args.command == "recommend":
            matches, misses = score_inventory(dataset, scorer)
            recommendations = build_recommendations(dataset.targets, matches, misses)
            output = write_recommendations(recommendations, args.output)
            print(f"Wrote {len(recommendations)} recommendations to {output}")
            return 0
        else:
            crawl_results = {}
            if args.crawl:
                candidates = select_uncertain_candidates(dataset.matches, dataset.misses, scorer, args.crawl_limit)
                crawler = SelectiveCrawler(args.cache)
                for candidate in candidates:
                    crawl_results[candidate.url] = crawler.crawl(candidate.url)
                outcomes = {}
                for result in crawl_results.values():
                    outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
                print(f"Selective crawl candidates: {len(candidates)}; outcomes: {outcomes}")
            matches, misses = write_scored_outputs(dataset, args.output_dir, scorer, crawl_results)
            print(f"Wrote {matches} and {misses}")
            return 0
    except (InputValidationError, LabelValidationError) as exc:
        print(f"Input validation failed: {exc}")
        return 2
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        return 2
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote report to {args.output}")
    else:
        print(rendered)
    return 0


def _make_scorer(model_name: str | None) -> URLRelevanceScorer:
    """Construct the default scorer or an explicitly requested local encoder."""
    try:
        semantic = SentenceTransformerSemanticScorer(model_name) if model_name else None
    except RuntimeError as exc:
        raise RuntimeError(str(exc)) from exc
    return URLRelevanceScorer(semantic_model=semantic)


if __name__ == "__main__":
    raise SystemExit(main())

