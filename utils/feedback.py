"""
Session-scoped feedback storage (no database) — append-only JSON lines file.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import config

logger = logging.getLogger(__name__)

FEEDBACK_FILE = config.EXPORT_FOLDER / "feedback.jsonl"


def save_feedback(
    session_id: str,
    helpful: bool,
    comment: Optional[str] = None,
    survey: bool = False,
) -> None:
    """Persist feedback entry to local JSONL file."""
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "session_id": session_id,
        "helpful": helpful,
        "comment": (comment or "").strip()[:2000],
        "survey": survey,
    }
    try:
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        logger.info("Feedback saved for session %s", session_id[:8])
    except OSError as exc:
        logger.warning("Could not save feedback: %s", exc)
