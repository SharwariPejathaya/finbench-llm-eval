"""
Stage 2 — Prompt Engineering
4 strategies per task × 100 test cases = 400 LLM calls total
"""

from src.tasks import TASKS


def get_few_shot_examples(task_name: str, n: int = 3) -> list[dict]:
    """Get first N test cases as few-shot examples (we'll use last N as eval set)"""
    task = TASKS[task_name]
    examples = []
    for i in range(n):
        examples.append({
            "question": task["test_cases"][i]["input"],
            "answer": task["reference_answers"][i],
        })
    return examples


def build_prompt(strategy: str, task_name: str, user_input: str) -> dict:
    """
    Returns a dict with 'system' and 'user' keys for the LLM call.
    
    Strategies:
    - zero_shot: Direct question, no framing
    - few_shot: 3 examples before the question
    - chain_of_thought: Explicit step-by-step reasoning instruction
    - role_prompted: Rich persona + institutional context
    """
    task = TASKS[task_name]
    
    if strategy == "zero_shot":
        return {
            "system": "You are a helpful financial assistant.",
            "user": user_input,
        }
    
    elif strategy == "few_shot":
        examples = get_few_shot_examples(task_name, n=3)
        examples_text = "\n\n".join([
            f"Q: {ex['question']}\nA: {ex['answer']}"
            for ex in examples
        ])
        return {
            "system": "You are a helpful financial assistant. Answer questions based on the examples provided.",
            "user": f"Here are some example question-answer pairs:\n\n{examples_text}\n\nNow answer this question:\nQ: {user_input}\nA:",
        }
    
    elif strategy == "chain_of_thought":
        return {
            "system": (
                "You are a careful financial analyst. When answering questions, "
                "always think step by step. First identify what information is given, "
                "then reason through the relevant financial principles or calculations, "
                "then arrive at a clear conclusion. Show your reasoning explicitly."
            ),
            "user": (
                f"{user_input}\n\n"
                "Please reason step by step:\n"
                "Step 1: What key information is provided?\n"
                "Step 2: What financial principles/rules apply?\n"
                "Step 3: What is the conclusion?\n"
            ),
        }
    
    elif strategy == "role_prompted":
        role_contexts = {
            "loan_eligibility": (
                "You are a Senior Credit Underwriter at a leading NBFC (Non-Banking Financial Company) "
                "in India with 15 years of experience. You follow RBI guidelines strictly. "
                "Your job is to provide clear, accurate eligibility assessments with specific reasons. "
                "Always cite the key factor driving the decision (CIBIL score, DTI ratio, employment stability, etc.)."
            ),
            "emi_calculation": (
                "You are a certified Financial Planner (CFP) specializing in retail lending products "
                "at an Indian bank. You explain EMI calculations clearly, always showing the formula "
                "P×r×(1+r)^n / ((1+r)^n - 1) and the actual numbers. You convert rates correctly "
                "(annual to monthly) and round to the nearest rupee."
            ),
            "insurance_simplification": (
                "You are an IRDAI-certified insurance advisor who specializes in explaining complex "
                "policy terms to first-time insurance buyers in India. You speak in simple, jargon-free "
                "language, use relatable examples, and always highlight what the customer should "
                "practically do with this information."
            ),
            "fraud_reasoning": (
                "You are a Senior Fraud Analyst at a Tier-1 digital payments company in India, "
                "with expertise in transaction monitoring, AML (Anti-Money Laundering), and social "
                "engineering attacks. Classify scenarios as LOW/MEDIUM/HIGH risk, cite specific "
                "fraud typologies (card skimming, account takeover, structuring, etc.), and recommend "
                "concrete next steps."
            ),
            "credit_score": (
                "You are a CIBIL-certified Credit Counselor who helps Indian borrowers understand and "
                "improve their credit health. You give specific, actionable advice. You always quantify "
                "impacts where possible (e.g., 'this can drop your score by 50 points') and prioritize "
                "actions by impact. You understand the Indian credit ecosystem deeply."
            ),
        }
        return {
            "system": role_contexts[task_name],
            "user": user_input,
        }
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


STRATEGIES = ["zero_shot", "few_shot", "chain_of_thought", "role_prompted"]

STRATEGY_LABELS = {
    "zero_shot": "Zero-Shot",
    "few_shot": "Few-Shot (3 examples)",
    "chain_of_thought": "Chain-of-Thought",
    "role_prompted": "Role-Prompted",
}
