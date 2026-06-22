"""
PII Redaction Layer — strips Protected Health Information before any LLM call.
Uses regex-based recognition (no torch dependency) covering HIPAA identifiers.
Maintains a restoration map so final output can be re-personalized for display.
"""

import re
import uuid
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ── HIPAA-aligned PII patterns ──────────────────────────────────────────────

PATTERNS = [
    # MRN / patient ID
    ("MRN",        r'\bMRN[:\s#]*([A-Z0-9\-]{4,12})\b'),
    # Dates (DOB, admission, discharge)
    ("DATE",       r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b'),
    ("DATE_LONG",  r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b'),
    # Phone numbers
    ("PHONE",      r'\b(\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4})\b'),
    # SSN
    ("SSN",        r'\b(\d{3}-\d{2}-\d{4})\b'),
    # ZIP codes
    ("ZIP",        r'\b(\d{5}(?:-\d{4})?)\b'),
    # Email
    ("EMAIL",      r'\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b'),
    # Doctor/patient names — common title patterns
    ("NAME",       r'\b(Dr\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b'),
    ("PATIENT",    r'\bpatient[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b'),
    # Ages
    ("AGE",        r'\b(\d{1,3})[- ]?(?:year[s]?[- ]?old|y/?o)\b'),
    # Hospital/facility names — flag common suffixes
    ("FACILITY",   r'\b([A-Z][a-zA-Z\s]+(?:Hospital|Medical Center|Clinic|Health System|Healthcare))\b'),
]

@dataclass
class RedactionResult:
    redacted_text: str
    restoration_map: dict = field(default_factory=dict)
    redaction_count: int = 0
    entity_types_found: list = field(default_factory=list)

    def to_audit_entry(self) -> dict:
        return {
            "redaction_count": self.redaction_count,
            "entity_types": self.entity_types_found,
            "restoration_map_size": len(self.restoration_map),
        }


class PIIRedactor:
    """
    Redacts PHI from clinical text before LLM processing.
    Produces a restoration map to re-personalize final output.
    """

    def __init__(self):
        self._compiled = [
            (label, re.compile(pattern, re.IGNORECASE))
            for label, pattern in PATTERNS
        ]

    def redact(self, text: str, session_id: Optional[str] = None) -> RedactionResult:
        """
        Replace all detected PII with placeholder tokens.
        Returns redacted text + restoration map.
        """
        restoration_map = {}
        entity_types_found = set()
        redacted = text
        count = 0

        for label, pattern in self._compiled:
            def replacer(m, lbl=label):
                nonlocal count
                original = m.group(0)
                token = f"[{lbl}_{count:03d}]"
                restoration_map[token] = original
                count += 1
                entity_types_found.add(lbl)
                return token

            redacted = pattern.sub(replacer, redacted)

        logger.info(
            f"PII redaction complete | session={session_id} | "
            f"entities={count} | types={list(entity_types_found)}"
        )

        return RedactionResult(
            redacted_text=redacted,
            restoration_map=restoration_map,
            redaction_count=count,
            entity_types_found=list(entity_types_found),
        )

    def restore(self, text: str, restoration_map: dict) -> str:
        """Re-personalize output text for patient-facing display."""
        restored = text
        for token, original in restoration_map.items():
            restored = restored.replace(token, original)
        return restored

    def redact_for_log(self, restoration_map: dict) -> str:
        """Safe audit log entry — never logs actual PHI values."""
        return json.dumps({
            token: f"<{token.split('_')[0]}>"
            for token in restoration_map
        })
