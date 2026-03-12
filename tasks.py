"""
tasks.py – Task definitions for the 'Red Flag FAQ Generator' pipeline.

Pipeline order:
  1. extraction_task     → Data Extractor
  2. accounting_task     → Accounting Assessor
  3. macro_task          → Macro Assessor
  4. faq_task            → Managing Director
"""

from crewai import Task


def build_tasks(agents: dict, company_document: str = "") -> list:
    """Create and return the ordered list of tasks for the crew.

    Args:
        agents: dict of agent instances keyed by role slug.
        company_document: raw text of the uploaded corporate document.
                          Appended directly to the first task description so
                          it flows through the sequential pipeline automatically.
    """

    doc_block = (
        f"\n\n--- CORPORATE DOCUMENT ---\n{company_document}\n--- END DOCUMENT ---"
        if company_document else ""
    )

    # ── 1. Financial Data Extraction ─────────────────────────────────────────
    extraction_task = Task(
        description=(
            "You will be given unstructured corporate documents for the target company "
            "(e.g. information memorandum, audited accounts, management accounts). "
            "Extract all hard financial facts and organise them into the following "
            "structured sections:\n"
            "  • Revenue: total, by segment, by geography, by top-5 customers "
            "(with % of total)\n"
            "  • Margins: gross, EBITDA, EBIT, net — actuals for the last 3 years\n"
            "  • Cash flow: operating, investing, financing — last 3 years\n"
            "  • Balance sheet: total assets, net debt, working capital, capex\n"
            "  • Contingent liabilities, off-balance-sheet items, and any disclosed "
            "warranties or litigation\n"
            "Cite the source document section for every figure."
            + doc_block
        ),
        agent=agents["data_extractor"],
        expected_output=(
            "A structured financial fact-pack in Markdown table format, covering all "
            "sections listed above, with every figure source-cited. Flag any figures "
            "that appear inconsistent across documents."
        ),
    )

    # ── 2. Accounting & Quality-of-Earnings Assessment ────────────────────────
    accounting_task = Task(
        description=(
            "Using the financial fact-pack produced by the Data Extractor, perform a "
            "rigorous accounting and quality-of-earnings review of the target company. "
            "Specifically:\n"
            "  • Calculate the cash conversion ratio (Operating CF / EBITDA) for each "
            "of the last 3 years and flag any deterioration\n"
            "  • Identify aggressive revenue recognition policies (e.g. bill-and-hold, "
            "% completion, channel stuffing signals)\n"
            "  • Analyse accruals: compute the accruals ratio and flag outliers\n"
            "  • Assess whether growth is organic or acquisition-driven; strip out "
            "M&A contributions where possible\n"
            "  • Highlight related-party transactions, audit qualifications, or auditor "
            "changes\n"
            "  • Note any working-capital deterioration that suggests receivables "
            "padding or inventory build\n"
            "For each red flag, assign a severity (High / Medium / Low) and estimate "
            "the potential EBITDA or valuation impact."
        ),
        agent=agents["accounting_assessor"],
        expected_output=(
            "A prioritised red-flag register in Markdown, containing: flag description, "
            "supporting evidence (with figures from the fact-pack), severity rating, "
            "and estimated valuation impact. Conclude with an overall quality-of-earnings "
            "score (1–5, where 1 = highly aggressive)."
        ),
    )

    # ── 3. Macro & Supply-Chain Risk Assessment ───────────────────────────────
    macro_task = Task(
        description=(
            "CRITICAL INSTRUCTION: You are strictly limited to a MAXIMUM OF 2 SEARCH "
            "QUERIES using your tool. Do not endlessly search. Gather what you can in "
            "2 searches and move on.\n\n"
            "Using the financial fact-pack and your live web-search tool (max 2 queries), "
            "assess the most significant macro, geopolitical, and supply-chain "
            "vulnerabilities facing the target company. Prioritise:\n"
            "  • Supplier concentration: the single Shenzhen factory supplying 85% of "
            "raw inputs — search for current news on manufacturing disruptions or "
            "US-China trade tensions\n"
            "  • Geographic revenue risk: US (41%) and China (38%) concentration — "
            "search for relevant tariff or regulatory developments\n"
            "Use your 2 searches on the highest-impact risks only, then synthesise "
            "your findings immediately."
        ),
        agent=agents["macro_assessor"],
        expected_output=(
            "A concise macro risk register covering 2-3 macroeconomic risks in Markdown. "
            "Each risk must include: category (Geopolitical / Supply Chain / Regulatory), "
            "one supporting web-search citation with date, likelihood/impact rating "
            "(High / Medium / Low), and a one-sentence mitigation note."
        ),
    )

    # ── 4. Buyer FAQ Synthesis ────────────────────────────────────────────────
    faq_task = Task(
        description=(
            "You have received three inputs: the financial fact-pack, the accounting "
            "red-flag register, and the macro risk register for the target company. "
            "As the deal lead, synthesise these into exactly 5 'Buyer FAQ' questions "
            "that a sophisticated acquirer must demand answers to before exclusivity. "
            "For each question:\n"
            "  • State the question clearly and directly — no diplomatic softening\n"
            "  • Reference the specific red flag(s) that motivated the question\n"
            "  • Explain the commercial consequence if the risk is confirmed "
            "(e.g. price chip, escrow, earn-out, walk away)\n"
            "  • Specify the evidence or management response needed to resolve it\n"
            "Order the questions from most to least deal-critical. "
            "The tone should be that of an experienced MD preparing their IC paper — "
            "forensic, fair, and unapologetically commercial."
        ),
        agent=agents["managing_director"],
        expected_output=(
            "A numbered list of EXACTLY 5 penetrating Buyer FAQ questions. "
            "You MUST generate 5 questions. If you do not have enough data for 5 "
            "questions, extrapolate based on standard industry risks to reach exactly 5. "
            "Each entry must include: the question (bold), the motivating red flag(s), "
            "the commercial consequence, and the resolution requirement. "
            "End with a one-paragraph deal assessment summarising the overall risk "
            "profile and recommended next steps."
        ),
    )

    return [extraction_task, accounting_task, macro_task, faq_task]
