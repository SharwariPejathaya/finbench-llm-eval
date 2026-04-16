"""
Main Evaluation Pipeline
Orchestrates all 5 stages end-to-end.
Usage:
    python run_evaluation.py --models gemini-1.5-flash llama-3.1-8b-instant --tasks all
    python run_evaluation.py --dry-run
"""

import os
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
load_dotenv()
from src.tasks import get_all_test_cases, TASKS
from src.prompts import build_prompt, STRATEGIES
from src.llm_runner import call_llm, get_available_models, check_api_keys, SUPPORTED_MODELS
from src.scoring import score_single_response, compute_prompt_sensitivity, aggregate_scores

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def run_full_evaluation(
    models: list[str],
    tasks: Optional[list[str]] = None,
    strategies: Optional[list[str]] = None,
    dry_run: bool = False,
    use_cache: bool = True,
    output_file: Optional[str] = None,
) -> dict:
    """
    Run the complete evaluation harness.
    
    Returns:
        results dict with all scores, aggregated by model/strategy/task
    """
    strategies = strategies or STRATEGIES
    all_cases = get_all_test_cases()
    
    if tasks:
        all_cases = [c for c in all_cases if c["task"] in tasks]
    
    total_calls = len(all_cases) * len(models) * len(strategies)
    
    logger.info(f"{'='*60}")
    logger.info(f"FINTECH LLM EVALUATION HARNESS")
    logger.info(f"{'='*60}")
    logger.info(f"Models: {models}")
    logger.info(f"Strategies: {strategies}")
    logger.info(f"Test cases: {len(all_cases)}")
    logger.info(f"Total LLM calls: {total_calls}")
    logger.info(f"Dry run: {dry_run}")
    logger.info(f"{'='*60}")
    
    if dry_run:
        logger.info("DRY RUN — no actual API calls made")
        return {"dry_run": True, "planned_calls": total_calls}
    
    # ── Raw results storage ──
    raw_results = []   # individual call results
    completed = 0
    errors = 0
    
    # ── Main evaluation loop ──
    for case in all_cases:
        task = case["task"]
        case_idx = case["case_index"]
        user_input = case["input"]
        reference = case["reference"]
        
        # Collect all strategy responses for this case+model (for sensitivity metric)
        for model in models:
            strategy_responses = {}
            
            for strategy in strategies:
                prompt = build_prompt(strategy, task, user_input)
                
                logger.info(
                    f"[{completed+1}/{total_calls}] "
                    f"{SUPPORTED_MODELS.get(model, {}).get('display', model)} | "
                    f"{strategy} | task={task} | case={case_idx}"
                )
                
                result = call_llm(
                    model=model,
                    system=prompt["system"],
                    user=prompt["user"],
                    use_cache=use_cache,
                )
                
                strategy_responses[strategy] = result["response"]
                completed += 1
                
                if result["error"]:
                    errors += 1
                    logger.warning(f"Error: {result['error']}")
            
            # Score each strategy response, with sensitivity computed across all strategies
            for strategy in strategies:
                response = strategy_responses.get(strategy)
                scores = score_single_response(
                    response=response,
                    reference=reference,
                    all_strategy_responses=strategy_responses,
                )
                
                raw_results.append({
                    "task": task,
                    "case_index": case_idx,
                    "model": model,
                    "model_display": SUPPORTED_MODELS.get(model, {}).get("display", model),
                    "strategy": strategy,
                    "input": user_input,
                    "reference": reference,
                    "response": response,
                    "latency_ms": 0,  # tracked per call above
                    **scores,
                })
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation complete. {completed} calls, {errors} errors.")
    
    # ── Aggregate results ──
    aggregated = _aggregate_results(raw_results, models, strategies)
    
    # ── Build final output ──
    output = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "models": models,
            "strategies": strategies,
            "task_count": len(TASKS) if not tasks else len(tasks),
            "total_calls": total_calls,
            "errors": errors,
        },
        "raw_results": raw_results,
        "aggregated": aggregated,
        "leaderboard": _build_leaderboard(aggregated),
        "failure_examples": _extract_failures(raw_results),
    }
    
    # ── Save to disk ──
    if output_file is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = RESULTS_DIR / f"eval_{ts}.json"
    
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2, default=str)
    
    logger.info(f"Results saved to: {output_file}")
    
    return output


def _aggregate_results(raw_results: list, models: list, strategies: list) -> dict:
    """Aggregate scores by (model, strategy, task) and (model, strategy) overall"""
    from collections import defaultdict
    
    # Group results
    groups = defaultdict(list)
    for r in raw_results:
        key_full = (r["model"], r["strategy"], r["task"])
        key_ms = (r["model"], r["strategy"])
        key_mt = (r["model"], r["task"])
        key_m = r["model"]
        
        groups[("model_strategy_task", key_full)].append(r)
        groups[("model_strategy", key_ms)].append(r)
        groups[("model_task", key_mt)].append(r)
        groups[("model", key_m)].append(r)
    
    aggregated = {}
    for (level, key), results in groups.items():
        agg = aggregate_scores(results)
        
        if level == "model_strategy_task":
            model, strategy, task = key
            aggregated.setdefault(model, {}).setdefault(strategy, {})[task] = agg
        elif level == "model_strategy":
            model, strategy = key
            aggregated.setdefault(model, {}).setdefault(strategy, {})["_overall"] = agg
        elif level == "model_task":
            model, task = key
            aggregated.setdefault(model, {}).setdefault("_task_overall", {})[task] = agg
        elif level == "model":
            aggregated.setdefault(key, {})["_overall"] = agg
    
    return aggregated


def _build_leaderboard(aggregated: dict) -> list:
    """Build ranked leaderboard by composite score"""
    entries = []
    
    for model, model_data in aggregated.items():
        for strategy, strategy_data in model_data.items():
            if strategy.startswith("_"):
                continue
            overall = strategy_data.get("_overall", {})
            if overall:
                entries.append({
                    "model": model,
                    "strategy": strategy,
                    "composite_score": overall.get("avg_composite_score", 0),
                    "faithfulness": overall.get("avg_faithfulness_score", 0),
                    "hallucination_safety": round(1 - overall.get("avg_hallucination_risk", 1), 3),
                    "sensitivity": overall.get("avg_sensitivity_score"),
                })
    
    return sorted(entries, key=lambda x: x["composite_score"], reverse=True)


def _extract_failures(raw_results: list, n: int = 20) -> list:
    """Extract worst-performing examples for the dashboard failure viewer"""
    valid = [r for r in raw_results if r.get("response") is not None]
    sorted_by_score = sorted(valid, key=lambda r: r.get("composite_score", 1))
    
    failures = []
    for r in sorted_by_score[:n]:
        failures.append({
            "task": r["task"],
            "model": r["model_display"],
            "strategy": r["strategy"],
            "input": r["input"][:200],
            "response": (r["response"] or "")[:400],
            "reference": r["reference"][:300],
            "composite_score": r.get("composite_score", 0),
            "faithfulness_score": r.get("faithfulness_score", 0),
            "hallucination_flags": r.get("hallucination_flags", []),
        })
    
    return failures


def main():
    parser = argparse.ArgumentParser(description="Fintech LLM Evaluation Harness")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Models to evaluate (default: all with valid API keys)")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Tasks to run (default: all 5 tasks)")
    parser.add_argument("--strategies", nargs="+", default=None,
                        help="Prompt strategies (default: all 4)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan the run without making API calls")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable response caching")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file path")
    
    args = parser.parse_args()
    
    # Check API keys
    keys = check_api_keys()
    logger.info(f"API keys configured: {keys}")
    
    # Select models
    models = args.models or get_available_models()
    if not models:
        logger.error("No models available! Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY")
        return
    
    # Validate models
    invalid = [m for m in models if m not in SUPPORTED_MODELS]
    if invalid:
        logger.error(f"Unknown models: {invalid}. Supported: {list(SUPPORTED_MODELS.keys())}")
        return
    
    run_full_evaluation(
        models=models,
        tasks=args.tasks,
        strategies=args.strategies,
        dry_run=args.dry_run,
        use_cache=not args.no_cache,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
