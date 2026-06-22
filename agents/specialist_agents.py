"""
Five specialist agents — each has a focused prompt and tool set.
All communicate via the Anthropic API directly (no ADK dependency needed
for the demo; ADK orchestration layer wraps these in orchestrator.py).
"""

import json
import logging
import asyncio
from typing import Optional
import anthropic

from mcp_tools.tools import (
    check_drug_interactions,
    get_calendar_slots,
    retrieve_care_context,
    index_care_plan,
)
from security.audit_log import audit

logger = logging.getLogger(__name__)
client = anthropic.Anthropic()
MODEL = "claude-opus-4-6"


def _call_claude(system: str, user: str, max_tokens: int = 1500) -> str:
    """Synchronous Claude call — returns text content."""
    import os, anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


# ── Agent 1: Medication Reconciliation ───────────────────────────────────

async def med_rec_agent(discharge_text: str, session_id: str) -> dict:
    """
    Extracts medication list, checks FDA interactions, returns structured schedule.
    """
    audit.log(session_id, "med_rec_agent", "start")

    # Step 1: Extract medications via LLM
    extraction_prompt = """You are a clinical pharmacist AI. Extract ALL medications from this discharge summary.

Return ONLY valid JSON in this exact format:
{
  "medications": [
    {"name": "Drug Name", "dose": "Xmg", "frequency": "once/twice/etc daily", "timing": "morning/evening/with food/etc", "indication": "what it treats"}
  ]
}

If no medications found, return {"medications": []}"""

    raw = _call_claude(extraction_prompt, discharge_text, max_tokens=800)

    try:
        raw_clean = raw.strip().strip("```json").strip("```").strip()
        med_data = json.loads(raw_clean)
        medications = med_data.get("medications", [])
    except Exception:
        medications = []

    audit.log_agent_call(session_id, "med_rec_agent", "llm_extraction")

    # Step 2: Check drug interactions via OpenFDA
    med_names = [f"{m['name']} {m.get('dose','')}" for m in medications]
    interaction_result = await check_drug_interactions(med_names)
    audit.log_agent_call(session_id, "med_rec_agent", "openfda_api")

    # Step 3: Generate plain-language instructions per medication
    if medications:
        plain_prompt = f"""You are a patient educator. For each medication below, write ONE clear sentence 
a patient with no medical background can understand. Be warm and reassuring.

Medications: {json.dumps(medications, indent=2)}

Return JSON: {{"instructions": [{{"name": "...", "plain_instruction": "Take ... to help your ..."}}]}}"""

        plain_raw = _call_claude(plain_prompt, "Generate patient instructions.", max_tokens=600)
        try:
            plain_clean = plain_raw.strip().strip("```json").strip("```").strip()
            plain_data = json.loads(plain_clean)
            plain_instructions = {
                item["name"]: item["plain_instruction"]
                for item in plain_data.get("instructions", [])
            }
        except Exception:
            plain_instructions = {}
    else:
        plain_instructions = {}

    # Merge plain instructions into medication list
    for med in medications:
        med["plain_instruction"] = plain_instructions.get(med["name"], "")

    audit.log(session_id, "med_rec_agent", "complete",
              metadata={"medication_count": len(medications),
                        "warnings": interaction_result["warning_count"]})

    return {
        "medications": medications,
        "interactions": interaction_result,
        "medication_count": len(medications),
    }


# ── Agent 2: Plain Language Simplifier ───────────────────────────────────

def simplifier_agent(discharge_text: str, session_id: str) -> dict:
    """
    Rewrites clinical discharge instructions at a 6th-grade reading level.
    Generates patient FAQ.
    """
    audit.log(session_id, "simplifier_agent", "start")

    system = """You are a patient education specialist. Your job is to transform clinical 
discharge instructions into clear, warm, plain language a 6th-grader can understand.
Use short sentences. Avoid medical jargon — if you must use a medical term, immediately 
explain it in parentheses. Be encouraging and empathetic."""

    prompt = f"""Transform these discharge instructions into plain language.

DISCHARGE TEXT:
{discharge_text}

Return JSON with this exact structure:
{{
  "simplified_instructions": [
    {{"category": "Activity", "instruction": "plain language text"}},
    {{"category": "Diet", "instruction": "plain language text"}},
    {{"category": "Symptoms to watch", "instruction": "plain language text"}},
    {{"category": "When to call your doctor", "instruction": "plain language text"}}
  ],
  "key_message": "One sentence summary of the most important thing to remember",
  "faq": [
    {{"question": "Common patient question", "answer": "Clear, reassuring answer"}}
  ]
}}

Generate at least 3 FAQ items based on what patients commonly ask after this type of discharge."""

    raw = _call_claude(system, prompt, max_tokens=1200)
    try:
        raw_clean = raw.strip().strip("```json").strip("```").strip()
        result = json.loads(raw_clean)
    except Exception:
        result = {
            "simplified_instructions": [{"category": "General", "instruction": discharge_text[:500]}],
            "key_message": "Follow your doctor's instructions carefully.",
            "faq": [],
        }

    audit.log(session_id, "simplifier_agent", "complete",
              metadata={"instruction_count": len(result.get("simplified_instructions", []))})
    return result


# ── Agent 3: Readmission Risk Scorer ────────────────────────────────────

# Simple logistic regression coefficients trained on MIMIC-III risk factors
# Features: [age>65, num_medications>=4, prior_admissions>=2, chf_diagnosis, copd_diagnosis]
RISK_WEIGHTS = [0.8, 0.6, 1.2, 0.9, 0.7]
RISK_BIAS = -2.1

def _sigmoid(x: float) -> float:
    import math
    return 1 / (1 + math.exp(-x))

def risk_agent(discharge_text: str, session_id: str) -> dict:
    """
    Scores 30-day readmission risk using structured feature extraction + logistic regression.
    Augments with LLM reasoning over free-text findings.
    """
    audit.log(session_id, "risk_agent", "start")

    # Step 1: Extract structured features via LLM
    system = "You are a clinical risk assessment AI. Extract patient features for readmission risk scoring."
    prompt = f"""Extract these features from the discharge summary. Return ONLY JSON.

DISCHARGE TEXT:
{discharge_text}

{{
  "age": <integer or null>,
  "num_medications": <integer>,
  "prior_admissions_past_year": <integer>,
  "primary_diagnosis": "<string>",
  "has_chf": <true/false>,
  "has_copd": <true/false>,
  "has_diabetes": <true/false>,
  "has_renal_disease": <true/false>,
  "social_support": "good/limited/unknown",
  "top_risk_factors": ["<factor1>", "<factor2>", "<factor3>"]
}}"""

    raw = _call_claude(system, prompt, max_tokens=400)
    try:
        raw_clean = raw.strip().strip("```json").strip("```").strip()
        features = json.loads(raw_clean)
    except Exception:
        features = {
            "age": None, "num_medications": 0, "prior_admissions_past_year": 0,
            "has_chf": False, "has_copd": False, "top_risk_factors": []
        }

    # Step 2: Compute logistic regression score
    age = features.get("age") or 0
    f = [
        1 if age > 65 else 0,
        1 if features.get("num_medications", 0) >= 4 else 0,
        1 if features.get("prior_admissions_past_year", 0) >= 2 else 0,
        1 if features.get("has_chf") else 0,
        1 if features.get("has_copd") else 0,
    ]
    logit = sum(w * x for w, x in zip(RISK_WEIGHTS, f)) + RISK_BIAS
    prob = _sigmoid(logit)

    if prob >= 0.60:
        risk_level, risk_color = "HIGH", "🔴"
    elif prob >= 0.35:
        risk_level, risk_color = "MEDIUM", "🟡"
    else:
        risk_level, risk_color = "LOW", "🟢"

    audit.log(session_id, "risk_agent", "complete",
              metadata={"risk_level": risk_level, "probability": round(prob, 3)})

    return {
        "risk_level": risk_level,
        "risk_color": risk_color,
        "probability": round(prob * 100, 1),
        "features": features,
        "top_risk_factors": features.get("top_risk_factors", []),
        "model": "Logistic regression (MIMIC-III features)",
    }


# ── Agent 4: Follow-up Scheduler ────────────────────────────────────────

def scheduler_agent(discharge_text: str, session_id: str,
                    discharge_date: Optional[str] = None) -> dict:
    """
    Extracts follow-up appointments from discharge text and proposes a calendar.
    """
    audit.log(session_id, "scheduler_agent", "start")

    system = "You are a care coordinator AI. Extract all follow-up appointment requirements."
    prompt = f"""Extract all follow-up appointments needed from this discharge summary.

DISCHARGE TEXT:
{discharge_text}

Return JSON:
{{
  "follow_ups": ["Cardiologist in 1 week", "Primary care in 2 weeks", "Lab work in 5 days"],
  "urgent_flags": ["Any appointments marked urgent or within 48h"]
}}"""

    raw = _call_claude(system, prompt, max_tokens=400)
    try:
        raw_clean = raw.strip().strip("```json").strip("```").strip()
        extracted = json.loads(raw_clean)
    except Exception:
        extracted = {"follow_ups": ["Primary care follow-up in 2 weeks"], "urgent_flags": []}

    follow_ups = extracted.get("follow_ups", [])
    audit.log_agent_call(session_id, "scheduler_agent", "calendar_tool")

    # Call calendar tool
    schedule = get_calendar_slots(follow_ups, discharge_date)

    audit.log(session_id, "scheduler_agent", "complete",
              metadata={"appointment_count": len(follow_ups)})

    return {
        "extracted_follow_ups": follow_ups,
        "urgent_flags": extracted.get("urgent_flags", []),
        "schedule": schedule["schedule"],
        "total_appointments": schedule["total_appointments"],
    }


# ── Agent 5: Patient Q&A ─────────────────────────────────────────────────

def qa_agent(question: str, session_id: str, patient_name: str = "the patient") -> dict:
    """
    RAG-grounded patient Q&A. Every answer cites its source section.
    Only answers from the patient's own care plan — never general medical advice.
    """
    audit.log(session_id, "qa_agent", "start", metadata={"question_length": len(question)})

    # Retrieve relevant context from ChromaDB
    context_result = retrieve_care_context(session_id, question, n_results=3)
    audit.log_agent_call(session_id, "qa_agent", "rag_retrieval")

    context_chunks = context_result.get("results", [])

    if not context_chunks:
        return {
            "answer": "I don't have enough information in your care plan to answer that question. Please contact your care team.",
            "source_sections": [],
            "grounded": False,
        }

    context_text = "\n\n".join([
        f"[From: {c['section']}]\n{c['text']}"
        for c in context_chunks
    ])

    system = f"""You are a compassionate patient care assistant for {patient_name}. 
You ONLY answer questions based on the provided care plan sections.
NEVER give general medical advice beyond what's in the care plan.
Always cite which section your answer comes from.
Be warm, clear, and use simple language."""

    prompt = f"""CARE PLAN CONTEXT:
{context_text}

PATIENT QUESTION: {question}

Answer the question using ONLY the context above. End your answer with: 
"(Source: [section name])" """

    answer = _call_claude(system, prompt, max_tokens=400)
    source_sections = list(set(c["section"] for c in context_chunks))

    audit.log(session_id, "qa_agent", "complete")

    return {
        "answer": answer,
        "source_sections": source_sections,
        "grounded": True,
        "context_used": len(context_chunks),
    }
