"""
Stage 3 — Multi-LLM Evaluation Runner
Supports: Gemini (google-generativeai), Groq (groq), OpenAI (openai)
Includes: rate limiting, caching, retry logic, progress tracking
"""

import os
import json
import time
import hashlib
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime

logger = logging.getLogger(__name__)

CACHE_DIR = Path("results/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_MODELS = {
    "gemini-1.5-flash": {"provider": "gemini", "display": "Gemini 1.5 Flash"},
    "gemini-1.5-pro":   {"provider": "gemini", "display": "Gemini 1.5 Pro"},
    "llama-3.1-8b-instant":   {"provider": "groq", "display": "Llama 3.1 8B"},
    "llama-3.3-70b-versatile": {"provider": "groq", "display": "Llama 3.3 70B"},
    "gemma2-9b-it":            {"provider": "groq", "display": "Gemma2 9B"},
    "gpt-4o-mini":    {"provider": "openai", "display": "GPT-4o Mini"},
}


def _cache_key(model: str, system: str, user: str) -> str:
    content = f"{model}||{system}||{user}"
    return hashlib.md5(content.encode()).hexdigest()


def _get_cached(key: str) -> Optional[str]:
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)["response"]
    return None


def _save_cache(key: str, response: str):
    cache_file = CACHE_DIR / f"{key}.json"
    with open(cache_file, "w") as f:
        json.dump({"response": response, "timestamp": datetime.now().isoformat()}, f)


def call_gemini(model: str, system: str, user: str) -> str:
    try:
        import google.generativeai as genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")
        genai.configure(api_key=api_key)
        
        full_prompt = f"{system}\n\n{user}" if system else user
        m = genai.GenerativeModel(model)
        response = m.generate_content(full_prompt)
        return response.text
    except Exception as e:
        logger.error(f"Gemini error ({model}): {e}")
        raise


def call_groq(model: str, system: str, user: str) -> str:
    try:
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")
        client = Groq(api_key=api_key)
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        
        chat = client.chat.completions.create(model=model, messages=messages, max_tokens=1024)
        return chat.choices[0].message.content
    except Exception as e:
        logger.error(f"Groq error ({model}): {e}")
        raise


def call_openai(model: str, system: str, user: str) -> str:
    try:
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")
        client = OpenAI(api_key=api_key)
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        
        response = client.chat.completions.create(model=model, messages=messages, max_tokens=1024)
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"OpenAI error ({model}): {e}")
        raise


def call_llm(
    model: str,
    system: str,
    user: str,
    use_cache: bool = True,
    retry_attempts: int = 3,
    retry_delay: float = 2.0,
) -> dict:
    """
    Unified LLM call with caching, retry, and timing.
    Returns dict with 'response', 'model', 'latency_ms', 'error'
    """
    cache_key = _cache_key(model, system, user)
    
    if use_cache:
        cached = _get_cached(cache_key)
        if cached:
            return {"response": cached, "model": model, "latency_ms": 0, "error": None, "cached": True}
    
    provider_info = SUPPORTED_MODELS.get(model, {})
    provider = provider_info.get("provider", "unknown")
    
    for attempt in range(retry_attempts):
        try:
            start = time.time()
            
            if provider == "gemini":
                response = call_gemini(model, system, user)
            elif provider == "groq":
                response = call_groq(model, system, user)
            elif provider == "openai":
                response = call_openai(model, system, user)
            else:
                raise ValueError(f"Unknown provider for model: {model}")
            
            latency_ms = int((time.time() - start) * 1000)
            
            if use_cache:
                _save_cache(cache_key, response)
            
            return {
                "response": response,
                "model": model,
                "latency_ms": latency_ms,
                "error": None,
                "cached": False,
            }
        
        except Exception as e:
            if attempt < retry_attempts - 1:
                wait = retry_delay * (2 ** attempt)
                logger.warning(f"Attempt {attempt+1} failed for {model}: {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                logger.error(f"All {retry_attempts} attempts failed for {model}: {e}")
                return {
                    "response": None,
                    "model": model,
                    "latency_ms": 0,
                    "error": str(e),
                    "cached": False,
                }


def get_available_models() -> list[str]:
    available = []
    if os.environ.get("GEMINI_API_KEY"):
        available.extend(["gemini-1.5-flash"])
    if os.environ.get("GROQ_API_KEY"):
        available.extend(["llama-3.1-8b-instant", "llama-3.3-70b-versatile"])
    if os.environ.get("OPENAI_API_KEY"):
        available.extend(["gpt-4o-mini"])
    return available


def check_api_keys() -> dict:
    """Returns status of all API keys"""
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY")),
        "groq": bool(os.environ.get("GROQ_API_KEY")),
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
    }
