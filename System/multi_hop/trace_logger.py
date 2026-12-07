"""JSONL trace logger for multi-hop retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import EMBEDDING_MODEL_NAME


class TraceLogger:
    """Append per-subquestion trace records to question JSONL file."""

    def __init__(self, trace_dir: Path) -> None:
        """Create trace logger rooted at ``trace_dir``.

        Args:
            trace_dir: Directory containing per-question trace files.
        """
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def log(self, question_id: str, payload: dict[str, Any]) -> Path:
        """Append one JSON line to the question trace file.

        Args:
            question_id: Stable question identifier.
            payload: Trace payload for one sub-question.

        Returns:
            Full path to the trace file.
        """
        path = self.trace_dir / f"{question_id}.jsonl"
        enriched = {"embedding_model": EMBEDDING_MODEL_NAME, **payload}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(enriched, ensure_ascii=False) + "\n")
        return path
