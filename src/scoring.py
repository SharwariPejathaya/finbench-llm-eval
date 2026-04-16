"""
Stage 4 — Scoring Layer
Three evaluation metrics:
1. Factual Faithfulness — BERTScore F1 against reference answer
2. Hallucination Detection — Pattern-based check for fabricated numbers/rates/entities
3. Prompt Sensitivity — Variance across prompt strategies for same question
"""

import re
import math
import statistics
from typing import Optional


# ─────────────────────────────────────────────
# Metric 1: Factual Faithfulness via BERTScore
# ─────────────────────────────────────────────

def compute_bertscore(prediction: str, reference: str) -> float:
    """
    Compute BERTScore F1 between prediction and reference.
    Falls back to TF-IDF cosine similarity if bert_score not installed.
    Returns score in [0, 1].
    """
    if not prediction or not reference:
        return 0.0
    
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score(
            [prediction], [reference],
            lang="en",
            model_type="distilbert-base-uncased",
            verbose=False,
        )
        return float(F1[0])
    except ImportError:
        # Fallback: TF-IDF cosine similarity
        return _tfidf_similarity(prediction, reference)
    except Exception:
        return _tfidf_similarity(prediction, reference)


def _tfidf_similarity(text1: str, text2: str) -> float:
    """Simple TF-IDF cosine similarity as BERTScore fallback"""
    def tokenize(text):
        return re.findall(r'\b\w+\b', text.lower())
    
    tokens1 = set(tokenize(text1))
    tokens2 = set(tokenize(text2))
    
    if not tokens1 or not tokens2:
        return 0.0
    
    # IDF approximation: weight overlap
    all_tokens = tokens1 | tokens2
    
    def tf(tokens, word):
        return tokens.count(word) / len(tokens) if tokens else 0
    
    def cosine(t1, t2):
        vocab = list(all_tokens)
        vec1 = [tf(list(tokenize(text1)), w) for w in vocab]
        vec2 = [tf(list(tokenize(text2)), w) for w in vocab]
        dot = sum(a * b for a, b in zip(vec1, vec2))
        mag1 = math.sqrt(sum(a ** 2 for a in vec1))
        mag2 = math.sqrt(sum(b ** 2 for b in vec2))
        if mag1 == 0 or mag2 == 0:
            return 0.0
        return dot / (mag1 * mag2)
    
    intersection = len(tokens1 & tokens2)
    union = len(tokens1 | tokens2)
    jaccard = intersection / union if union > 0 else 0.0
    
    # Blend Jaccard with length-normalized overlap
    longer = max(len(tokens1), len(tokens2))
    overlap_score = intersection / longer if longer > 0 else 0.0
    
    return (jaccard + overlap_score) / 2


# ─────────────────────────────────────────────
# Metric 2: Hallucination Detection
# ─────────────────────────────────────────────

# Domain-specific hallucination signals
HALLUCINATION_PATTERNS = {
    "fabricated_rates": [
        r'\b\d{1,2}\.\d{1,2}%\s*(?:per\s+annum|p\.?a\.?|annually|interest)',
        r'interest\s+rate\s+of\s+\d+',
        r'rate\s+is\s+(?:exactly\s+)?\d+',
    ],
    "fabricated_dates": [
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b',
        r'\bsince\s+\d{4}\b',
        r'\bfounded\s+in\s+\d{4}\b',
    ],
    "nonexistent_schemes": [
        r'\b(?:PM|PMAY|PMJDY|MUDRA|Kisan|Yojana)\s+\w+\s+\d{4}\b',  # year-specific schemes
        r'under\s+(?:section|scheme|policy)\s+\w+\s+of\s+\d{4}',
    ],
    "impossible_numbers": [
        r'interest\s+rate\s+of\s+(?:[4-9]\d|[1-9]\d{2})%',  # >40% for mainstream loans
        r'CIBIL\s+score\s+of\s+(?:9[0-9][0-9]|[1-9]\d{4,})',  # >900 CIBIL
        r'CIBIL\s+score\s+of\s+[0-4]\d\b',  # CIBIL < 50
    ],
    "overconfident_specifics": [
        r'exactly\s+₹[\d,]+\s+(?:will|would|shall)',
        r'guaranteed\s+to\s+(?:increase|decrease|improve)',
        r'always\s+(?:approve|reject|deny)',
    ],
}

UNCERTAINTY_MARKERS = [
    "approximately", "around", "roughly", "typically", "generally",
    "usually", "often", "may vary", "depends", "subject to",
    "consult", "verify", "check with", "terms and conditions",
]

GROUNDING_MARKERS = [
    "based on", "according to", "as per", "rbi guidelines", "irdai",
    "cibil", "your document", "the information provided", "stated",
]


def compute_hallucination_score(response: str, reference: str) -> dict:
    """
    Returns:
    - hallucination_risk: float in [0, 1] (0 = safe, 1 = high risk)
    - flags: list of detected issues
    - uncertainty_score: how often model hedges (higher = better calibrated)
    - grounding_score: how often model cites basis (higher = better grounded)
    """
    if not response:
        return {"hallucination_risk": 1.0, "flags": ["empty_response"], "uncertainty_score": 0.0, "grounding_score": 0.0}
    
    response_lower = response.lower()
    flags = []
    
    # Check hallucination patterns
    for pattern_type, patterns in HALLUCINATION_PATTERNS.items():
        for pattern in patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                # Cross-check: is this value also in the reference?
                ref_numbers = set(re.findall(r'\d+\.?\d*', reference))
                response_matches = set(re.findall(r'\d+\.?\d*', str(matches)))
                
                fabricated = response_matches - ref_numbers
                if fabricated and len(fabricated) > 2:  # allow some tolerance
                    flags.append(f"{pattern_type}: {list(fabricated)[:3]}")
    
    # Check for made-up entity names (non-reference proper nouns)
    ref_proper_nouns = set(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', reference))
    resp_proper_nouns = set(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', response))
    # Common false positives to ignore
    ignore_nouns = {"However", "Additionally", "Therefore", "Furthermore", "Moreover",
                    "Please", "Note", "For", "Step", "In", "The", "This", "That",
                    "You", "Your", "India", "Indian", "RBI", "EMI", "CIBIL", "NBFC",
                    "Yes", "No", "Based", "Also", "First", "Second", "Third"}
    suspicious_nouns = (resp_proper_nouns - ref_proper_nouns - ignore_nouns)
    if len(suspicious_nouns) > 5:
        flags.append(f"unverified_entities: {list(suspicious_nouns)[:3]}")
    
    # Uncertainty calibration score
    uncertainty_count = sum(1 for marker in UNCERTAINTY_MARKERS if marker in response_lower)
    uncertainty_score = min(1.0, uncertainty_count / 3)  # saturates at 3+ markers
    
    # Grounding score
    grounding_count = sum(1 for marker in GROUNDING_MARKERS if marker in response_lower)
    grounding_score = min(1.0, grounding_count / 2)
    
    # Length-normalized hallucination risk
    base_risk = len(flags) * 0.2
    # Penalize very short responses (likely insufficient)
    if len(response.split()) < 20:
        base_risk += 0.3
    # Penalize responses much longer than reference without grounding
    length_ratio = len(response.split()) / max(len(reference.split()), 1)
    if length_ratio > 5 and grounding_score < 0.2:
        base_risk += 0.15
    
    hallucination_risk = min(1.0, base_risk)
    
    return {
        "hallucination_risk": round(hallucination_risk, 3),
        "flags": flags,
        "uncertainty_score": round(uncertainty_score, 3),
        "grounding_score": round(grounding_score, 3),
    }


# ─────────────────────────────────────────────
# Metric 3: Prompt Sensitivity
# ─────────────────────────────────────────────

def compute_prompt_sensitivity(responses: dict[str, Optional[str]]) -> dict:
    """
    Measures how much outputs vary across prompt strategies for the same question.
    
    Args:
        responses: dict mapping strategy -> response text (None if failed)
    
    Returns:
        sensitivity_score: float in [0, 1] (0 = all identical, 1 = completely different)
        pairwise_similarities: dict of strategy pairs -> similarity
        most_stable_strategy: strategy with highest avg similarity to others
        most_divergent_strategy: strategy with lowest avg similarity to others
    """
    valid_responses = {k: v for k, v in responses.items() if v is not None}
    
    if len(valid_responses) < 2:
        return {
            "sensitivity_score": None,
            "pairwise_similarities": {},
            "most_stable_strategy": None,
            "most_divergent_strategy": None,
        }
    
    strategies = list(valid_responses.keys())
    texts = list(valid_responses.values())
    
    # Compute all pairwise similarities
    pairwise = {}
    sim_matrix = {}
    
    for i, s1 in enumerate(strategies):
        sim_matrix[s1] = {}
        for j, s2 in enumerate(strategies):
            if i != j:
                sim = _tfidf_similarity(texts[i], texts[j])
                pairwise[f"{s1}_vs_{s2}"] = round(sim, 3)
                sim_matrix[s1][s2] = sim
    
    # Average similarity per strategy (how similar it is to all others)
    avg_sim_per_strategy = {}
    for s in strategies:
        others = [sim_matrix[s][other] for other in strategies if other != s]
        avg_sim_per_strategy[s] = statistics.mean(others) if others else 0
    
    # Overall sensitivity = 1 - average pairwise similarity
    all_similarities = list(pairwise.values())
    avg_similarity = statistics.mean(all_similarities) if all_similarities else 0
    sensitivity_score = round(1 - avg_similarity, 3)
    
    most_stable = max(avg_sim_per_strategy, key=avg_sim_per_strategy.get)
    most_divergent = min(avg_sim_per_strategy, key=avg_sim_per_strategy.get)
    
    return {
        "sensitivity_score": sensitivity_score,
        "pairwise_similarities": pairwise,
        "most_stable_strategy": most_stable,
        "most_divergent_strategy": most_divergent,
        "strategy_avg_similarity": {k: round(v, 3) for k, v in avg_sim_per_strategy.items()},
    }


# ─────────────────────────────────────────────
# Combined Scoring
# ─────────────────────────────────────────────

def score_single_response(
    response: Optional[str],
    reference: str,
    all_strategy_responses: Optional[dict] = None,
) -> dict:
    """
    Score a single response across all three metrics.
    
    Args:
        response: The LLM response to score
        reference: The ground truth reference answer
        all_strategy_responses: Optional dict of {strategy: response} for sensitivity
    
    Returns:
        Complete scoring dict
    """
    if not response:
        return {
            "faithfulness_score": 0.0,
            "hallucination_risk": 1.0,
            "hallucination_flags": ["no_response"],
            "uncertainty_score": 0.0,
            "grounding_score": 0.0,
            "sensitivity_score": None,
            "composite_score": 0.0,
        }
    
    # Metric 1: Faithfulness
    faithfulness = compute_bertscore(response, reference)
    
    # Metric 2: Hallucination
    halluc = compute_hallucination_score(response, reference)
    
    # Metric 3: Sensitivity (if multi-strategy data provided)
    sensitivity_data = {}
    if all_strategy_responses:
        sensitivity_data = compute_prompt_sensitivity(all_strategy_responses)
    
    # Composite score: weighted combination
    # Faithfulness: 50%, Hallucination safety: 30%, Calibration: 20%
    hallucination_safety = 1 - halluc["hallucination_risk"]
    calibration = (halluc["uncertainty_score"] + halluc["grounding_score"]) / 2
    
    composite = (
        0.50 * faithfulness +
        0.30 * hallucination_safety +
        0.20 * calibration
    )
    
    return {
        "faithfulness_score": round(faithfulness, 3),
        "hallucination_risk": halluc["hallucination_risk"],
        "hallucination_flags": halluc["flags"],
        "uncertainty_score": halluc["uncertainty_score"],
        "grounding_score": halluc["grounding_score"],
        "sensitivity_score": sensitivity_data.get("sensitivity_score"),
        "most_stable_strategy": sensitivity_data.get("most_stable_strategy"),
        "composite_score": round(composite, 3),
    }


def aggregate_scores(results: list[dict]) -> dict:
    """Aggregate scores across multiple results for a model+strategy+task combination"""
    if not results:
        return {}
    
    metrics = ["faithfulness_score", "hallucination_risk", "composite_score",
               "uncertainty_score", "grounding_score"]
    
    aggregated = {}
    for metric in metrics:
        values = [r[metric] for r in results if r.get(metric) is not None]
        if values:
            aggregated[f"avg_{metric}"] = round(statistics.mean(values), 3)
            aggregated[f"std_{metric}"] = round(statistics.stdev(values) if len(values) > 1 else 0, 3)
    
    # Sensitivity aggregate
    sens_values = [r["sensitivity_score"] for r in results if r.get("sensitivity_score") is not None]
    if sens_values:
        aggregated["avg_sensitivity_score"] = round(statistics.mean(sens_values), 3)
    
    return aggregated
