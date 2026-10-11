"""Export Claude Code JSONL session history to normalized transcript files.

Reads JSONL files where each line is a session message, groups messages
by ``session.id``, and writes one JSON file per session into the output
directory (``eval/data/``, which is git-ignored).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _output_name(session_id: str) -> str:
    """Return a stable filename for a session, using the full session id.

    Full id is used (not truncated) to guarantee distinct session ids
    never collide, even when prefixes overlap.
    """
    return f"session_{session_id}.json"


def export_transcripts(jsonl_path: Path, output_dir: Path) -> list[Path]:
    """Normalize a Claude Code JSONL file into per-session transcript files.

    Each line in *jsonl_path* should be a JSON object. Lines with a
    ``session.id`` field are grouped into sessions; all other lines are
    skipped.

    Args:
        jsonl_path: Path to the source JSONL file.
        output_dir: Directory for the normalized output files.

    Returns:
        List of paths to written transcript files (sorted for
        deterministic ordering).

    Raises:
        FileNotFoundError: If *jsonl_path* does not exist.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    sessions: dict[str, list[dict[str, Any]]] = {}

    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        sid = entry.get("session", {}).get("id") if isinstance(entry, dict) else None
        if not sid or not isinstance(sid, str):
            continue
        sessions.setdefault(sid, []).append(entry)

    written: list[Path] = []
    for sid, messages in sessions.items():
        out_path = output_dir / _output_name(sid)
        out_path.write_text(
            json.dumps(
                {"session_id": sid, "messages": messages},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        written.append(out_path)

    written.sort()
    return written
