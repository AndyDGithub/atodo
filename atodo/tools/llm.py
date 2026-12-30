import json
import os
import re

import ollama
from langchain_ollama import ChatOllama
from pydantic import BaseModel


def get_llm(model: str) -> ChatOllama:
    # Contexte explicite : avec la valeur par défaut d'Ollama, un prompt long peut être tronqué sans erreur.
    return ChatOllama(model=model, temperature=0, num_ctx=int(os.environ.get("ATODO_NUM_CTX", "8192")))


def supports_tools(model: str) -> bool:
    """Le modèle sait-il appeler des outils ? (gpt-oss, qwen3 : oui ; phi4, deepseek-coder-v2 : non)"""
    return "tools" in (ollama.show(model).capabilities or [])


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning/thinking models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def invoke_structured(llm: ChatOllama, prompt: str, schema: type[BaseModel], max_retries: int = 3) -> dict:
    """Invoke LLM with Ollama grammar-constrained structured output.

    Uses with_structured_output() which sends the full JSON schema to Ollama,
    forcing token-level compliance.  Falls back to free-text extraction on
    failure so the agent can still make progress with models that don't
    support grammar sampling.
    """
    structured_llm = llm.with_structured_output(schema)

    for attempt in range(max_retries):
        try:
            result = structured_llm.invoke(prompt)
            return result.model_dump()
        except Exception as e:
            print(f"  ⚠️  Structured output attempt {attempt + 1}/{max_retries} failed: {e}")

    # Fallback: free-text extraction (handles models that don't support grammar)
    print("  ⚠️  Structured output unavailable — falling back to free-text JSON extraction...")
    response = invoke_llm(llm, prompt, max_retries=max_retries)
    return extract_json(response)


def invoke_llm(llm: ChatOllama, prompt: str, max_retries: int = 3) -> str:
    """Invoke an LLM and retry if it returns an empty (or thinking-only) response."""
    for attempt in range(max_retries):
        raw = llm.invoke(prompt).content
        text = _strip_thinking(raw)
        if text:
            return text
        print(f"  ⚠️  LLM returned empty/thinking-only response (attempt {attempt + 1}/{max_retries}), retrying...")
    raise RuntimeError(
        f"LLM returned empty responses {max_retries} times in a row — "
        "model may be overloaded, context too long, or prompt too large"
    )


def extract_json(text: str) -> dict | list:
    """Parse JSON from a free-text LLM response, tolerating fences and truncation."""
    if not text or not text.strip():
        raise ValueError("LLM returned an empty response")

    text = _strip_thinking(text)
    if not text:
        raise ValueError("LLM response contained only <think> blocks with no JSON output")

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Closed code block  (``` ... ```)
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        inner = match.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            repaired = _repair_truncated_json(inner)
            if repaired is not None:
                return repaired

    # Truncated / unclosed code block  (``` with no closing ```)
    match = re.search(r"```(?:json)?\s*\n?(.*)", text, re.DOTALL)
    if match:
        inner = match.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            repaired = _repair_truncated_json(inner)
            if repaired is not None:
                return repaired

    # First complete {...} or [...] block
    for pattern in (r"\{.*\}", r"\[.*\]"):
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    # Last resort: repair truncated JSON
    repaired = _repair_truncated_json(text)
    if repaired is not None:
        return repaired

    raise ValueError(f"No valid JSON found in LLM response:\n{text[:300]}")


def _repair_truncated_json(text: str) -> dict | list | None:
    """Close unclosed strings/brackets/braces in a truncated JSON string and parse."""
    stack: list[str] = []
    in_string = False
    escape_next = False

    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()

    if not in_string and not stack:
        return None  # Already valid — no repair needed

    closers = ("\"" if in_string else "") + "".join(reversed(stack))

    # When closing an open string, the content may contain raw newlines / control
    # characters which JSON forbids inside strings.  Try both raw and escaped.
    candidates: list[str] = []
    for base in (text, text.rstrip().rstrip(",")):
        candidates.append(base + closers)
        if in_string:
            # Escape raw newlines/tabs that may exist inside the open string
            escaped = re.sub(r'(?<!\\)\n', r'\\n', base)
            escaped = re.sub(r'(?<!\\)\r', r'\\r', escaped)
            escaped = re.sub(r'(?<!\\)\t', r'\\t', escaped)
            candidates.append(escaped + closers)

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    return None
