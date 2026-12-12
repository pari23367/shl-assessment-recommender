"""LLM access through the OpenAI-compatible endpoint the contract provides.

CONTRACT.md section 3: the container receives only OPENAI_API_KEY, OPENAI_BASE_URL
and PORT, and that endpoint is the only external service we may call. Everything
else -- model id, timeouts, retries -- is a constant here rather than an env var,
because no other variable is guaranteed to exist at evaluation time.
"""
import json
import logging
import os
import re

from openai import OpenAI

log = logging.getLogger("llm")

MODEL = "claude-haiku-5.5"          # per the starter README's allowed-model table
TIMEOUT = 11.0                      # two sequential calls must fit inside the 30 s cap
MAX_RETRIES = 1

_client: OpenAI | None = None


def client() -> OpenAI:
    """Built lazily. Never called at import time: /health must come up within 120 s
    even when OPENAI_BASE_URL is unreachable (CONTRACT.md section 3, rule 4)."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY") or "missing",
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
        )
    return _client


def complete_json(system: str, user: str, temperature: float = 0.0) -> dict:
    """One chat call that must come back as a JSON object. Raises on failure; every
    caller in agent.py has a non-LLM fallback for that case."""
    response = client().chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return parse_json(response.choices[0].message.content or "")


def parse_json(text: str) -> dict:
    """Pull the JSON object out of a model reply.

    Models wrap JSON in prose, code fences or <think> blocks. We strip those and take
    the outermost balanced object rather than a greedy regex, so trailing commentary
    after the closing brace cannot break the parse.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:index + 1], strict=False)
    raise ValueError(f"unbalanced JSON in model output: {text[:200]!r}")
