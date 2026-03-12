"""
main.py – Streamlit web application for the Red Flag FAQ Generator pipeline.

Run with:
    streamlit run main.py
"""

from __future__ import annotations  # enables tuple[...] syntax on Python 3.8

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from crewai import Crew, Process

from agents import build_agents
from tasks import build_tasks

# ── Config & env ──────────────────────────────────────────────────────────────
load_dotenv()

st.set_page_config(
    page_title="NexDeal — Red Flag FAQ Generator",
    page_icon=None,
    layout="wide",
)

MAX_CHARS = 80_000  # ~20k tokens — safe buffer under 30k TPM rate limit

# Per-agent status messages shown in the live tracker
AGENT_STATUS = {
    "Data Extractor": (
        "Parsing financial statements. Extracting revenue, margins, "
        "cash flow, balance sheet, and contingent liabilities."
    ),
    "Accounting Assessor": (
        "Reviewing accounts for red flags: cash conversion deterioration, "
        "aggressive revenue recognition, accrual anomalies, and auditor changes."
    ),
    "Macro Assessor": (
        "Running web searches. Assessing geopolitical, supply-chain, "
        "and macroeconomic exposure."
    ),
    "Managing Director": (
        "Synthesising all red flags into exactly five board-ready Buyer FAQ questions."
    ),
}


# ── PDF extraction ─────────────────────────────────────────────────────────────
def extract_text_from_pdf(uploaded_file) -> tuple[str, list[str]]:
    """Save the uploaded file to a temp path, extract text, and apply 80k cap."""
    warnings: list[str] = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
    finally:
        os.unlink(tmp_path)

    if not pages:
        raise ValueError("PyPDFLoader returned no pages. The PDF may be empty.")

    text = "\n\n".join(page.page_content for page in pages)

    if not text.strip():
        raise ValueError(
            "No extractable text found. The PDF may be a scanned image — "
            "try an OCR-enabled version."
        )

    if len(text) > MAX_CHARS:
        warnings.append(
            f"Document truncated: your PDF contains {len(text):,} characters "
            f"(approximately {len(text) // 4:,} tokens). Only the first "
            f"{MAX_CHARS:,} characters (~{MAX_CHARS // 4:,} tokens) will be "
            f"analysed to remain within API rate limits."
        )
        text = text[:MAX_CHARS]

    return text, warnings


# ── Task runner with live status updates ──────────────────────────────────────
def run_pipeline(tasks: list, status_container) -> str:
    """Execute tasks sequentially, updating the Streamlit status between each agent.

    This replicates crewai's internal __sequential_loop so we can inject
    UI updates between task executions without threading.
    """
    task_outcome = None

    for task in tasks:
        agent_name = task.agent.role
        detail = AGENT_STATUS.get(agent_name, "Analysing...")

        status_container.write(f"**{agent_name}**")
        status_container.write(f"{detail}")

        task_outcome = task.execute(task_outcome)

        status_container.write(f"*{agent_name} — complete.*")
        status_container.write("---")

    return task_outcome


# ── Page layout ───────────────────────────────────────────────────────────────
st.title("Red Flag FAQ Generator")
st.caption("Agentic M&A Due Diligence — Powered by CrewAI and Claude Sonnet")
st.markdown(
    "Upload a target company PDF — annual report, information memorandum, or "
    "management accounts — and the four-agent deal team will produce a "
    "board-ready Buyer FAQ identifying the critical pre-exclusivity questions."
)
st.markdown("---")

# ── Password gate ─────────────────────────────────────────────────────────────
access_code = st.text_input("Enter Access Code:", type="password")

if access_code != "NEXDEAL2026":
    st.info("Please enter the access code provided in your email to run the Deal Team pipeline.")
    st.stop()

st.success("Access Granted. Deal Team ready.")
st.markdown("---")

# ── Deal team overview ────────────────────────────────────────────────────────
with st.expander("The Deal Team", expanded=False):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
**Data Extractor** — Junior Analyst

Pulls hard financial facts from the raw document: revenue by segment and
customer, margins, cash flows, working capital, and contingent liabilities.
Organises findings into a structured, source-cited fact-pack.

---

**Accounting Assessor** — Forensic CPA / CFA

Analyses the fact-pack for quality-of-earnings issues: aggressive revenue
recognition, cash conversion deterioration, recurring "non-recurring" charges,
auditor changes, and working-capital anomalies. Assigns severity ratings and
estimates EBITDA impact for each red flag.
"""
        )

    with col2:
        st.markdown(
            """
**Macro Assessor** — Geopolitical Strategist

Uses live web search to surface supply-chain and macroeconomic vulnerabilities:
single-supplier or single-country concentration, tariff and sanctions exposure,
FX risk, and regulatory headwinds. All findings are grounded in dated sources.

---

**Managing Director** — Senior M&A Dealmaker

Synthesises the outputs of all three analysts into exactly five forensic Buyer FAQ
questions — the minimum threshold of disclosure required before exclusivity.
Each question is tied to a specific red flag, commercial consequence, and
evidence requirement.
"""
        )

st.markdown("---")

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded_pdf = st.file_uploader(
    "Target company document (PDF)",
    type=["pdf"],
    help="Annual report, information memorandum, or management accounts.",
)

# ── Run button ────────────────────────────────────────────────────────────────
run_button = st.button(
    "Run Agentic Due Diligence",
    type="primary",
    disabled=(uploaded_pdf is None),
)

# ── Pipeline execution ────────────────────────────────────────────────────────
if run_button and uploaded_pdf is not None:

    # 1. Extract text
    with st.spinner("Extracting text from document..."):
        try:
            document_text, warnings = extract_text_from_pdf(uploaded_pdf)
        except ValueError as e:
            st.error(f"Could not read PDF: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Unexpected error loading document: {e}")
            st.stop()

    for w in warnings:
        st.warning(w)

    st.info(
        f"Extracted {len(document_text):,} characters "
        f"(approximately {len(document_text) // 4:,} tokens) "
        f"from {uploaded_pdf.name}."
    )

    # 2. Build agents and tasks
    try:
        agents = build_agents()
        tasks = build_tasks(agents, document_text)
    except Exception as e:
        st.error(f"Failed to initialise agents: {e}")
        st.stop()

    # 3. Run pipeline with live status tracking
    st.markdown("### Pipeline Progress")

    with st.status(
        "Sequential analysis in progress — four agents, four tasks.",
        expanded=True,
    ) as pipeline_status:
        try:
            result = run_pipeline(tasks, pipeline_status)
            pipeline_status.update(
                label="Analysis complete.",
                state="complete",
                expanded=False,
            )
        except Exception as e:
            pipeline_status.update(label="Pipeline error.", state="error")
            st.error(f"Pipeline failed: {e}")
            st.stop()

    # 4. Render output
    st.markdown("---")
    st.markdown("### Buyer FAQ — Deal-Critical Questions for IC Submission")
    st.markdown(result)

    # 5. Download
    st.download_button(
        label="Download FAQs as Markdown",
        data=result,
        file_name=f"buyer_faq_{uploaded_pdf.name.replace('.pdf', '')}.md",
        mime="text/markdown",
    )
