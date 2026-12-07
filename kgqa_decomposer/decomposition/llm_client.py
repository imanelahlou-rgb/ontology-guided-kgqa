"""OpenAI client wrapper for decomposition prompts."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from kgqa_decomposer.config import DEFAULT_LOGS_PATH


class LlmClient:
    """Thin OpenAI wrapper with deterministic params and call logging."""

    def __init__(self, logs_path: str | Path = DEFAULT_LOGS_PATH):
        load_dotenv()
        self.client = OpenAI()
        self.logs_path = Path(logs_path)
        self.logs_path.parent.mkdir(parents=True, exist_ok=True)

    def complete(self, prompt: str, *, temperature: float = 0.0) -> str:
        attempts = 3
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    temperature=float(temperature),
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.choices[0].message.content or "{}"
                self._log_call(prompt, content)
                return content
            except RateLimitError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                time.sleep(2 ** (attempt - 1))
        if last_error is not None:
            raise last_error
        raise RuntimeError("LLM completion failed without an explicit error.")

    def _log_call(self, prompt: str, response: str) -> None:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt": prompt,
            "response": response,
        }
        with self.logs_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

