"""
Tamper-evident audit log — records every agent action, tool call, and data access.
HIPAA audit-trail compatible: who accessed what, when, result status.
"""

import json
import logging
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LOG_PATH = Path("carenav_audit.log")


def _hash_entry(entry: dict) -> str:
    """Chain hash for tamper-evidence — each entry includes hash of previous."""
    serialized = json.dumps(entry, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


class AuditLog:
    """
    Append-only structured audit log.
    Each entry: timestamp, session, agent, action, tool, status, hash.
    """

    def __init__(self, log_path: Path = LOG_PATH):
        self.log_path = log_path
        self._last_hash = "genesis"

    def log(
        self,
        session_id: str,
        agent: str,
        action: str,
        tool: Optional[str] = None,
        status: str = "success",
        metadata: Optional[dict] = None,
    ):
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "session": session_id,
            "agent": agent,
            "action": action,
            "tool": tool,
            "status": status,
            "meta": metadata or {},
            "prev_hash": self._last_hash,
        }
        entry["hash"] = _hash_entry(entry)
        self._last_hash = entry["hash"]

        line = json.dumps(entry, default=str)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

        logger.debug(f"AUDIT | {agent} | {action} | {status}")

    def log_redaction(self, session_id: str, redaction_result):
        self.log(
            session_id=session_id,
            agent="security/pii_redactor",
            action="redact_phi",
            status="success",
            metadata=redaction_result.to_audit_entry(),
        )

    def log_agent_call(self, session_id: str, agent: str, tool: str, status: str = "success"):
        self.log(session_id=session_id, agent=agent, action="tool_call", tool=tool, status=status)

    def recent_entries(self, n: int = 20) -> list:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text().strip().splitlines()
        return [json.loads(l) for l in lines[-n:]]


# Global singleton
audit = AuditLog()
