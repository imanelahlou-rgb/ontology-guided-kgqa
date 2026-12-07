from __future__ import annotations

import json
from pathlib import Path

from multi_hop.trace_logger import TraceLogger


def test_trace_logger_writes_jsonl(tmp_path: Path) -> None:
    logger = TraceLogger(tmp_path / "traces")
    path = logger.log("q_1", {"subquestion_index": 1, "value": 42})
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["value"] == 42
