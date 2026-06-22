"""
MCP Tool Layer — three tools exposed to the agent pipeline.

  1. check_drug_interactions()  →  OpenFDA REST API (free, no key)
  2. get_calendar_slots()       →  proposed follow-up schedule
  3. retrieve_care_context()    →  ChromaDB RAG over care plan

Tool logic is fully decoupled from agent prompts so each tool
is independently testable and swappable.
"""

import httpx
import json
import logging
import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# ── ChromaDB in-memory client ─────────────────────────────────────────────

_chroma_client = chromadb.Client()
_embedding_fn = embedding_functions.DefaultEmbeddingFunction()


def get_or_create_collection(session_id: str):
    name = f"session_{session_id[:8]}"
    try:
        return _chroma_client.get_collection(name, embedding_function=_embedding_fn)
    except Exception:
        return _chroma_client.create_collection(name, embedding_function=_embedding_fn)


# ── Tool 1: Drug Interaction Check ───────────────────────────────────────

async def check_drug_interactions(medications: list[str]) -> dict:
    """
    Query OpenFDA drug interaction endpoint for each medication.
    Returns structured warnings list.
    """
    warnings = []
    checked_pairs = set()

    async with httpx.AsyncClient(timeout=10.0) as client:
        for med in medications:
            med_clean = med.split()[0].lower()  # just drug name, no dose
            try:
                url = (
                    f"https://api.fda.gov/drug/label.json"
                    f"?search=openfda.brand_name:{med_clean}+OR+openfda.generic_name:{med_clean}"
                    f"&limit=1"
                )
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    results = data.get("results", [])
                    if results:
                        label = results[0]
                        interactions = label.get("drug_interactions", [])
                        if interactions:
                            warnings.append({
                                "drug": med,
                                "interaction_text": interactions[0][:300],
                                "source": "OpenFDA",
                            })
            except Exception as e:
                logger.warning(f"OpenFDA lookup failed for {med}: {e}")

    # Known critical pair check (supplement to API)
    critical_pairs = [
        (["warfarin", "coumadin"], ["furosemide", "lasix"],
         "Warfarin + Furosemide: Furosemide may displace warfarin from protein binding — monitor INR weekly."),
        (["metoprolol"], ["diltiazem", "verapamil"],
         "Beta-blocker + Calcium channel blocker: risk of bradycardia and AV block — monitor heart rate."),
        (["lisinopril", "enalapril"], ["potassium", "spironolactone"],
         "ACE inhibitor + potassium-sparing agent: risk of hyperkalemia — monitor potassium levels."),
        (["warfarin"], ["aspirin", "ibuprofen", "naproxen"],
         "Warfarin + NSAID: increased bleeding risk — avoid combination unless directed by physician."),
    ]

    meds_lower = [m.lower() for m in medications]
    for group_a, group_b, message in critical_pairs:
        has_a = any(any(g in m for g in group_a) for m in meds_lower)
        has_b = any(any(g in m for g in group_b) for m in meds_lower)
        pair_key = (tuple(group_a), tuple(group_b))
        if has_a and has_b and pair_key not in checked_pairs:
            checked_pairs.add(pair_key)
            warnings.append({
                "drug": "Interaction detected",
                "interaction_text": message,
                "source": "Clinical rules",
                "severity": "HIGH",
            })

    return {
        "medications_checked": medications,
        "warnings": warnings,
        "warning_count": len(warnings),
        "checked_at": datetime.utcnow().isoformat(),
    }


# ── Tool 2: Calendar Slot Generator ──────────────────────────────────────

SPECIALTY_WINDOWS = {
    "cardiologist":    {"days": 7,  "label": "Cardiology follow-up"},
    "primary care":    {"days": 14, "label": "Primary Care follow-up"},
    "lab":             {"days": 5,  "label": "Lab work"},
    "pulmonologist":   {"days": 10, "label": "Pulmonology follow-up"},
    "nephrologist":    {"days": 7,  "label": "Nephrology follow-up"},
    "endocrinologist": {"days": 14, "label": "Endocrinology follow-up"},
    "default":         {"days": 14, "label": "Follow-up appointment"},
}

def get_calendar_slots(follow_ups: list[str], discharge_date: Optional[str] = None) -> dict:
    """
    Generate proposed appointment schedule based on specialty-appropriate timing windows.
    """
    base = datetime.utcnow()
    if discharge_date:
        try:
            base = datetime.fromisoformat(discharge_date)
        except Exception:
            pass

    schedule = []
    for appt in follow_ups:
        appt_lower = appt.lower()
        window = SPECIALTY_WINDOWS["default"]
        for specialty, config in SPECIALTY_WINDOWS.items():
            if specialty in appt_lower:
                window = config
                break

        proposed_date = base + timedelta(days=window["days"])
        # Skip weekends
        while proposed_date.weekday() >= 5:
            proposed_date += timedelta(days=1)

        schedule.append({
            "appointment": appt,
            "label": window["label"],
            "proposed_date": proposed_date.strftime("%B %d, %Y"),
            "proposed_day": proposed_date.strftime("%A"),
            "days_from_discharge": window["days"],
            "time_suggestion": "Morning preferred (9–11 AM)",
            "calendar_event": {
                "title": window["label"],
                "date": proposed_date.strftime("%Y-%m-%d"),
                "notes": f"Post-discharge follow-up. Bring medication list and discharge summary.",
            }
        })

    schedule.sort(key=lambda x: x["days_from_discharge"])
    return {"schedule": schedule, "total_appointments": len(schedule)}


# ── Tool 3: RAG Retriever ─────────────────────────────────────────────────

def index_care_plan(session_id: str, care_plan_sections: dict):
    """
    Chunk and embed the finalized care plan into ChromaDB for Q&A retrieval.
    """
    collection = get_or_create_collection(session_id)
    documents, metadatas, ids = [], [], []

    for section_name, content in care_plan_sections.items():
        if not content:
            continue
        # Chunk large sections at ~400 chars
        chunks = [content[i:i+400] for i in range(0, len(content), 400)]
        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({"section": section_name, "chunk": i})
            ids.append(f"{session_id[:8]}_{section_name}_{i}")

    if documents:
        collection.add(documents=documents, metadatas=metadatas, ids=ids)
        logger.info(f"Indexed {len(documents)} chunks for session {session_id[:8]}")


def retrieve_care_context(session_id: str, query: str, n_results: int = 3) -> dict:
    """
    Retrieve most relevant care plan sections for a patient question.
    """
    try:
        collection = get_or_create_collection(session_id)
        results = collection.query(query_texts=[query], n_results=n_results)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        return {
            "query": query,
            "results": [
                {"text": doc, "section": meta.get("section", "unknown")}
                for doc, meta in zip(docs, metas)
            ],
            "source_count": len(docs),
        }
    except Exception as e:
        logger.error(f"RAG retrieval failed: {e}")
        return {"query": query, "results": [], "source_count": 0}
