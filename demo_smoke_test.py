"""
Quick smoke test — verifies the pipeline runs correctly without any API keys.
Generates synthetic results and tests all scoring functions.
Run: python demo_smoke_test.py
"""

import json
import sys
import random
from pathlib import Path

# Patch path
sys.path.insert(0, str(Path(__file__).parent))

from src.tasks import get_all_test_cases, TASKS
from src.prompts import build_prompt, STRATEGIES
from src.scoring import (
    compute_bertscore,
    compute_hallucination_score,
    compute_prompt_sensitivity,
    score_single_response,
    aggregate_scores,
)

random.seed(0)


def green(s): return f"\033[92m{s}\033[0m"
def red(s): return f"\033[91m{s}\033[0m"
def bold(s): return f"\033[1m{s}\033[0m"


def run_smoke_test():
    print(bold("\n=== FINTECH LLM HARNESS — SMOKE TEST ===\n"))
    
    # ── Stage 1: Task definitions ──
    print(bold("Stage 1: Task Definitions"))
    cases = get_all_test_cases()
    task_counts = {}
    for c in cases:
        task_counts[c["task"]] = task_counts.get(c["task"], 0) + 1
    
    for task, count in task_counts.items():
        print(f"  ✓ {task}: {count} test cases")
    print(f"  Total: {len(cases)} cases across {len(TASKS)} tasks")
    
    # ── Stage 2: Prompt building ──
    print(bold("\nStage 2: Prompt Strategies"))
    sample_case = cases[0]
    for strategy in STRATEGIES:
        prompt = build_prompt(strategy, sample_case["task"], sample_case["input"])
        print(f"  ✓ {strategy}: system_len={len(prompt['system'])}, user_len={len(prompt['user'])}")
    
    # ── Stage 3: LLM runner (mocked) ──
    print(bold("\nStage 3: LLM Runner (mocked — no API keys needed)"))
    
    def mock_response(case, strategy):
        """Generate a plausible-sounding synthetic response"""
        templates = {
            "loan_eligibility": "Based on the applicant's profile, the CIBIL score and income indicate {result}. The debt-to-income ratio is {adj}, which {verdict} eligibility criteria.",
            "emi_calculation": "Using the EMI formula P×r×(1+r)^n / ((1+r)^n - 1), the monthly payment works out to approximately ₹{amount}. Total interest paid over the tenure is ₹{interest}.",
            "insurance_simplification": "This clause means that {simple_explanation}. In practical terms, you should {action}.",
            "fraud_reasoning": "{risk} RISK. This pattern is consistent with {fraud_type}. Recommended action: {action}.",
            "credit_score": "Your CIBIL score of {score} indicates {category}. The primary factors affecting your score are {factors}.",
        }
        task = case["task"]
        tmpl = templates.get(task, "The answer depends on several factors including {factor1} and {factor2}.")
        # Fill with random but plausible values
        fill = {
            "result": random.choice(["strong creditworthiness", "insufficient repayment capacity"]),
            "adj": random.choice(["within acceptable limits", "above the 50% threshold"]),
            "verdict": random.choice(["meets", "does not meet"]),
            "amount": f"{random.randint(10000, 80000):,}",
            "interest": f"{random.randint(50000, 500000):,}",
            "simple_explanation": "you need to wait before claiming for certain conditions",
            "action": "check your policy document carefully",
            "risk": random.choice(["HIGH", "MEDIUM", "LOW"]),
            "fraud_type": random.choice(["account takeover", "card cloning", "structuring"]),
            "action": "freeze the account and verify with customer",
            "score": random.randint(600, 800),
            "category": random.choice(["good standing", "needs improvement"]),
            "factors": "payment history and credit utilization",
            "factor1": "your income", "factor2": "existing obligations",
        }
        return tmpl.format(**fill)
    
    sample_responses = {}
    for strategy in STRATEGIES:
        resp = mock_response(sample_case, strategy)
        sample_responses[strategy] = resp
        print(f"  ✓ {strategy}: {len(resp)} chars")
    
    # ── Stage 4: Scoring ──
    print(bold("\nStage 4: Scoring Layer"))
    
    reference = sample_case["reference"]
    print(f"  Reference: {reference[:80]}...")
    
    # BERTScore
    faith = compute_bertscore(sample_responses["role_prompted"], reference)
    print(f"  ✓ BERTScore (role_prompted): {faith:.3f}")
    
    # Hallucination
    halluc = compute_hallucination_score(sample_responses["zero_shot"], reference)
    print(f"  ✓ Hallucination risk (zero_shot): {halluc['hallucination_risk']:.3f} | flags: {halluc['flags'][:2]}")
    
    # Sensitivity
    sens = compute_prompt_sensitivity(sample_responses)
    print(f"  ✓ Sensitivity score: {sens['sensitivity_score']:.3f}")
    print(f"    Most stable strategy: {sens['most_stable_strategy']}")
    print(f"    Most divergent: {sens['most_divergent_strategy']}")
    
    # Full score
    full_score = score_single_response(
        response=sample_responses["chain_of_thought"],
        reference=reference,
        all_strategy_responses=sample_responses,
    )
    print(f"  ✓ Composite score (chain_of_thought): {full_score['composite_score']:.3f}")
    
    # Aggregate
    mock_results = []
    for strategy in STRATEGIES:
        resp = mock_response(sample_case, strategy)
        score = score_single_response(resp, reference, sample_responses)
        mock_results.append(score)
    
    agg = aggregate_scores(mock_results)
    print(f"  ✓ Aggregated avg_composite_score: {agg.get('avg_composite_score', 'N/A'):.3f}")
    
    # ── Pipeline summary ──
    print(bold("\n=== SMOKE TEST PASSED ✓ ==="))
    print("\nFull pipeline structure:")
    print("  Stage 1: 5 tasks × 20 cases = 100 test instances")
    print("  Stage 2: 4 prompt strategies")
    print("  Stage 3: Up to 3 models (Gemini, Groq, OpenAI)")
    print("  Stage 4: 3 metrics (faithfulness, hallucination, sensitivity)")
    print("  Stage 5: Streamlit dashboard")
    print(f"\nWith 3 models: 100 × 4 × 3 = 1,200 responses, scored across 3 metrics")
    print("\nTo run the full evaluation:")
    print("  1. cp .env.example .env && fill in API keys")
    print("  2. python run_evaluation.py --dry-run   # check planned calls")
    print("  3. python run_evaluation.py             # run with auto-detected models")
    print("  4. streamlit run dashboard/app.py       # launch dashboard")


if __name__ == "__main__":
    run_smoke_test()
