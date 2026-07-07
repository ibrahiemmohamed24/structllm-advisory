"""
structllm.llm

Thin client for a locally-running Ollama server. Talks to the REST API on
localhost so there is no cloud dependency and no API key. Thinking mode is
disabled by default (think=False) because this pipeline wants direct answers,
not reasoning traces.

The host can be overridden with the OLLAMA_HOST environment variable, which is
how the Docker container reaches the Ollama server running on the host machine.

The rest of the system depends only on `generate()`, so the backend (local
Ollama, a cloud API, a fine-tuned adapter) can be swapped without touching
callers.
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error


DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")


class OllamaError(RuntimeError):
    pass


def generate(prompt: str, system: str = "", model: str = DEFAULT_MODEL,
             host: str = DEFAULT_HOST, think: bool = False,
             temperature: float = 0.0, timeout: int = 120) -> str:
    """Send a single-turn chat request to Ollama and return the answer text."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {"temperature": temperature},
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/chat", data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise OllamaError(
            f"Could not reach Ollama at {host}. Is it running? ({e})") from e

    return body.get("message", {}).get("content", "").strip()


def is_available(host: str = DEFAULT_HOST) -> bool:
    """Quick check that the Ollama server is reachable."""
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _demo() -> None:
    if not is_available():
        print(f"Ollama is not reachable at {DEFAULT_HOST}. Start it and retry.")
        return
    out = generate(
        "Reply with only valid JSON: an object with a status field equal to ok",
        system="You output only what is asked, with no extra text.",
    )
    print("Model replied:", out)


if __name__ == "__main__":
    _demo()
