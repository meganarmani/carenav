"""
CareNav — Streamlit UI
Three panels: Upload → Care Plan Dashboard → Patient Q&A
"""

import streamlit as st
import asyncio
import json
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.orchestrator import run_pipeline
from agents.specialist_agents import qa_agent
from security.audit_log import audit

st.set_page_config(
    page_title="CareNav — AI Discharge Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
.main-header {
    background: linear-gradient(135deg, #0F2744 0%, #1A3D6B 100%);
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
}
.main-header h1 { color: white; margin: 0; font-size: 2rem; }
.main-header .sub { color: #8BB8E0; font-size: 0.9rem; margin-top: 0.3rem; }
.risk-high   { background: #FEF2F2; border: 2px solid #E24B4A; border-radius: 8px; padding: 0.8rem 1.2rem; }
.risk-medium { background: #FFFBEB; border: 2px solid #F59E0B; border-radius: 8px; padding: 0.8rem 1.2rem; }
.risk-low    { background: #F0FDF4; border: 2px solid #1D9E75; border-radius: 8px; padding: 0.8rem 1.2rem; }
.med-card    { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.8rem; margin-bottom: 0.5rem; }
.warn-box    { background: #FEF3C7; border: 1px solid #F59E0B; border-radius: 6px; padding: 0.6rem 0.9rem; font-size: 0.85rem; }
.chat-user   { background: #EEF2FF; border-radius: 12px 12px 12px 0; padding: 0.6rem 1rem; margin: 0.4rem 0; font-size: 0.9rem; }
.chat-agent  { background: #F0FDF4; border-radius: 12px 12px 0 12px; padding: 0.6rem 1rem; margin: 0.4rem 0; font-size: 0.9rem; }
.security-badge { background: #EEF2FF; border: 1px solid #7F77DD; border-radius: 6px; padding: 0.3rem 0.8rem; font-size: 0.75rem; color: #3730A3; display: inline-block; }
.step-complete { color: #1D9E75; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🏥 CareNav</h1>
    <div class="sub">Multi-Agent Discharge Intelligence · 5 AI Agents · Google ADK · Agents for Good</div>
</div>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────────────────

if "care_plan" not in st.session_state:
    st.session_state.care_plan = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None

# ── Sample discharge summary ──────────────────────────────────────────────

SAMPLE_SUMMARY = """DISCHARGE SUMMARY
Patient: John D., 67-year-old male
MRN: 7842901
Admission Date: 06/15/2026
Discharge Date: 06/22/2026
Attending Physician: Dr. Sarah Patel, MD

PRIMARY DIAGNOSIS: Acute decompensated heart failure (CHF), NYHA Class III

HOSPITAL COURSE:
Patient presented with worsening dyspnea and bilateral lower extremity edema.
Prior hospital admissions: 2 in the past 12 months for CHF exacerbation.
Treated with IV furosemide with significant clinical improvement.
Echocardiogram showed EF of 35%, mild mitral regurgitation.

DISCHARGE MEDICATIONS:
1. Metoprolol succinate 25mg - once daily every morning
2. Furosemide 40mg - twice daily with food (8am and 2pm)
3. Lisinopril 10mg - once daily in the evening
4. Warfarin 5mg - once daily at the same time each day
5. Potassium Chloride 20mEq - once daily with food

FOLLOW-UP INSTRUCTIONS:
- Weigh yourself every morning before eating. Call Dr. Patel if you gain more than 2 pounds in one day or 5 pounds in one week.
- Restrict sodium intake to less than 2 grams per day.
- Restrict fluid intake to less than 2 liters per day.
- Do not stop any medications without consulting your physician.

FOLLOW-UP APPOINTMENTS REQUIRED:
- Cardiologist (Dr. Patel) within 7 days of discharge
- Primary care physician within 2 weeks
- Lab work (BMP, INR check) within 5 days
- Repeat echocardiogram in 6 weeks

RETURN TO ER IF: Sudden weight gain >3 lbs overnight, severe shortness of breath at rest,
chest pain, fainting, or signs of bleeding (unusual bruising, blood in urine/stool).

Discharge to home with home health nursing 3x/week for first 2 weeks.
Patient and family educated on CHF management, medication compliance, and warning signs."""

# ── Tab layout ────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["📄 Upload & Process", "📋 Care Plan", "💬 Patient Q&A"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1: Upload & Process
# ════════════════════════════════════════════════════════════════════════════

with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Discharge Summary Input")

        input_mode = st.radio(
            "Input method",
            ["Use sample summary", "Paste text", "Upload PDF"],
            horizontal=True,
        )

        discharge_text = ""

        if input_mode == "Use sample summary":
            st.info("Using a synthetic discharge summary for demonstration.")
            discharge_text = SAMPLE_SUMMARY
            with st.expander("Preview discharge summary"):
                st.text(SAMPLE_SUMMARY)

        elif input_mode == "Paste text":
            discharge_text = st.text_area(
                "Paste discharge summary here",
                height=300,
                placeholder="Paste the clinical discharge summary text...",
            )

        elif input_mode == "Upload PDF":
            uploaded = st.file_uploader("Upload discharge summary PDF", type=["pdf"])
            if uploaded:
                try:
                    import fitz
                    doc = fitz.open(stream=uploaded.read(), filetype="pdf")
                    discharge_text = "\n".join(page.get_text() for page in doc)
                    st.success(f"PDF loaded: {len(discharge_text)} characters extracted")
                except Exception as e:
                    st.error(f"PDF extraction failed: {e}")

        st.markdown("---")

        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            placeholder="sk-ant-...",
            help="Your key is used only for this session and never stored.",
        )

        if st.button("🚀 Generate Care Plan", type="primary", disabled=not discharge_text):
            if not api_key:
                st.error("Please enter your Anthropic API key.")
            else:
                os.environ["ANTHROPIC_API_KEY"] = api_key

                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(step: str, pct: int):
                    progress_bar.progress(pct)
                    status_text.markdown(f"**{step}**")

                with st.spinner("Running CareNav pipeline..."):
                    try:
                        care_plan = asyncio.run(
                            run_pipeline(
                                discharge_text=discharge_text,
                                progress_callback=update_progress,
                            )
                        )
                        st.session_state.care_plan = care_plan
                        st.session_state.session_id = care_plan["session_id"]
                        st.session_state.chat_history = []

                        progress_bar.progress(100)
                        status_text.markdown(
                            f"<span class='step-complete'>✅ Care plan ready in {care_plan['elapsed_seconds']}s</span>",
                            unsafe_allow_html=True,
                        )
                        st.success("Care plan generated! Switch to the **Care Plan** tab.")

                    except Exception as e:
                        st.error(f"Pipeline error: {e}")
                        raise

    with col2:
        st.subheader("How CareNav Works")
        st.markdown("""
**Step 1 — PII Redaction**
All patient identifiers are masked before reaching any AI model.

**Step 2 — Parallel Agents** *(~40% faster)*
- 🔵 Med-Rec Agent → FDA drug checks
- 🟢 Simplifier Agent → plain language
- 🟡 Risk Agent → readmission score

**Step 3 — Sequential Agents**
- 📅 Scheduler → follow-up calendar
- 💬 Q&A Agent → patient chatbot

**Step 4 — Care Plan Output**
Personalized, actionable, and audited.
        """)

        st.markdown("---")
        st.markdown('<span class="security-badge">🔒 PII Redacted</span> '
                    '<span class="security-badge">📋 Audit Logged</span> '
                    '<span class="security-badge">🏥 HIPAA-aligned</span>',
                    unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2: Care Plan Dashboard
# ════════════════════════════════════════════════════════════════════════════

with tab2:
    if not st.session_state.care_plan:
        st.info("Generate a care plan in the Upload tab first.")
    else:
        cp = st.session_state.care_plan
        med_data = cp.get("medications", {})
        simp_data = cp.get("simplified", {})
        risk_data = cp.get("risk", {})
        sched_data = cp.get("schedule", {})

        # ── Top metrics row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Medications", med_data.get("medication_count", 0))
        m2.metric("Drug Warnings", med_data.get("interactions", {}).get("warning_count", 0))
        m3.metric("Follow-ups", sched_data.get("total_appointments", 0))
        m4.metric("Generated in", f"{cp.get('elapsed_seconds', 0)}s")

        st.markdown("---")

        col_left, col_right = st.columns([1, 1])

        # ── Left column: Medications + Risk
        with col_left:
            st.subheader("💊 Medications")
            medications = med_data.get("medications", [])
            for med in medications:
                st.markdown(f"""
<div class="med-card">
  <strong>{med.get('name', '')} {med.get('dose', '')}</strong><br>
  <small>🕐 {med.get('frequency', '')} · {med.get('timing', '')}</small><br>
  <small style="color:#475569">{med.get('plain_instruction', '')}</small>
</div>
""", unsafe_allow_html=True)

            warnings = med_data.get("interactions", {}).get("warnings", [])
            if warnings:
                st.subheader("⚠️ Drug Interaction Warnings")
                for w in warnings:
                    st.markdown(f'<div class="warn-box">⚠️ {w.get("interaction_text", "")}</div>',
                                unsafe_allow_html=True)

            st.markdown("---")
            st.subheader("🎯 Readmission Risk")
            risk_level = risk_data.get("risk_level", "UNKNOWN")
            risk_class = {"HIGH": "risk-high", "MEDIUM": "risk-medium", "LOW": "risk-low"}.get(risk_level, "risk-low")
            risk_emoji = risk_data.get("risk_color", "⚪")
            st.markdown(f"""
<div class="{risk_class}">
  <strong>{risk_emoji} {risk_level} RISK — {risk_data.get('probability', 0)}% probability</strong><br>
  <small>Model: {risk_data.get('model', '')}</small>
</div>
""", unsafe_allow_html=True)

            factors = risk_data.get("top_risk_factors", [])
            if factors:
                st.markdown("**Contributing factors:**")
                for f in factors:
                    st.markdown(f"- {f}")

        # ── Right column: Instructions + Schedule
        with col_right:
            st.subheader("📋 Your Instructions")
            key_msg = simp_data.get("key_message", "")
            if key_msg:
                st.info(f"**Key message:** {key_msg}")

            instructions = simp_data.get("simplified_instructions", [])
            for instr in instructions:
                with st.expander(f"📌 {instr.get('category', 'General')}"):
                    st.write(instr.get("instruction", ""))

            st.markdown("---")
            st.subheader("📅 Follow-up Schedule")
            schedule = sched_data.get("schedule", [])
            for appt in schedule:
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    st.markdown(f"**{appt.get('proposed_date', '')}**")
                    st.caption(appt.get("proposed_day", ""))
                with col_b:
                    st.markdown(appt.get("label", ""))
                    st.caption(appt.get("time_suggestion", ""))
                st.divider()

        # ── FAQ
        faq = simp_data.get("faq", [])
        if faq:
            st.markdown("---")
            st.subheader("❓ Frequently Asked Questions")
            for item in faq:
                with st.expander(item.get("question", "")):
                    st.write(item.get("answer", ""))

        # ── Security audit strip
        st.markdown("---")
        redact_summary = cp.get("redaction_summary", {})
        st.markdown(
            f'<span class="security-badge">🔒 {redact_summary.get("redaction_count", 0)} PHI entities redacted</span> '
            f'<span class="security-badge">📋 Full audit log written</span>',
            unsafe_allow_html=True,
        )

# ════════════════════════════════════════════════════════════════════════════
# TAB 3: Patient Q&A
# ════════════════════════════════════════════════════════════════════════════

with tab3:
    if not st.session_state.care_plan:
        st.info("Generate a care plan first to enable the Q&A chatbot.")
    else:
        st.subheader("💬 Ask Anything About Your Care Plan")
        st.caption("The Q&A agent answers only from your personal care plan — never generic medical advice.")

        # Display chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-agent">🏥 {msg["content"]}</div>', unsafe_allow_html=True)
                if msg.get("sources"):
                    st.caption(f"Source: {', '.join(msg['sources'])}")

        # Suggested questions
        st.markdown("**Suggested questions:**")
        suggestions = [
            "Can I drink alcohol with my medications?",
            "What should I do if I miss a dose?",
            "When should I call my doctor?",
            "What foods should I avoid?",
        ]
        cols = st.columns(2)
        for i, q in enumerate(suggestions):
            if cols[i % 2].button(q, key=f"sugg_{i}"):
                st.session_state._pending_question = q

        # Chat input
        question = st.chat_input("Ask a question about your care plan...")

        # Handle suggested question button
        if hasattr(st.session_state, "_pending_question"):
            question = st.session_state._pending_question
            del st.session_state._pending_question

        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})

            with st.spinner("Looking up your care plan..."):
                result = qa_agent(
                    question=question,
                    session_id=st.session_state.session_id,
                )

            answer = result.get("answer", "I couldn't find that in your care plan.")
            sources = result.get("source_sections", [])

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })
            st.rerun()
