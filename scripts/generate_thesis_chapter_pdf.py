#!/usr/bin/env python3
"""
Research-Grade PDF Generator for Chapter X — Results and Discussion
Metrology Compliance Reasoning Using Agentic RAG (OIML R 76-1:2006)

Key Features:
- Exact verbatim text preservation across all 22 sections (X.1 to X.22).
- Publication-quality typesetting with ReportLab (Academic Oxford Navy / Slate palette).
- All 13 main tables (Tables X.1 to X.13) with precise column formatting and wrapped cells.
- 4 Supporting Confusion Matrix Tables for Systems A, B, C, and D based on frozen M8 results.
- Dynamic two-pass header/footer ("Page X of Y", running title, header line rules).
- Formal display equations for regulatory formulas and piecewise decision logic.
"""

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
)
from reportlab.pdfgen import canvas


class AcademicNumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and render total page count and academic headers/footers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#4A5568"))
        
        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(
                54, 
                A4[1] - 36, 
                "Chapter X — Results and Discussion | Metrology Compliance Reasoning Using Agentic RAG"
            )
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(54, A4[1] - 40, A4[0] - 54, A4[1] - 40)
            
        # Running Footer (all pages)
        footer_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(A4[0] - 54, 30, footer_text)
        self.drawString(54, 30, "Metrology Compliance Reasoning Using Agentic RAG (OIML R 76-1:2006)")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(54, 42, A4[0] - 54, 42)
        
        self.restoreState()


def create_chapter_x_pdf(output_filename="Chapter_X_Results_and_Discussion.pdf"):
    pdf_path = Path(output_filename)
    
    # Page setup: A4 with 54pt (0.75in) margins -> usable width = 487.27 pt
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )
    
    styles = getSampleStyleSheet()
    
    # Palette
    c_primary = colors.HexColor("#1A365D")   # Deep Oxford Navy
    c_secondary = colors.HexColor("#2B6CB0") # Academic Slate Blue
    c_dark = colors.HexColor("#2D3748")      # Charcoal Body Text
    c_bg_light = colors.HexColor("#F7FAFC")  # Subtle Gray
    c_border = colors.HexColor("#CBD5E0")    # Border Gray
    c_accent_bg = colors.HexColor("#EDF2F7") # Header/Total Background
    c_highlight = colors.HexColor("#EBF8FF") # Highlighted row
    
    # Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=c_primary,
        spaceAfter=4,
    )
    
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=c_secondary,
        spaceAfter=10,
    )
    
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=c_primary,
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=c_secondary,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=c_dark,
        spaceAfter=5,
    )
    
    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3,
    )
    
    equation_style = ParagraphStyle(
        "EquationBlock",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=12,
        textColor=c_primary,
        alignment=1, # Center
        spaceBefore=4,
        spaceAfter=5,
    )
    
    table_caption_style = ParagraphStyle(
        "TableCaption",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=c_primary,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
    )
    
    th_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.white,
        alignment=0,
    )
    
    th_center_style = ParagraphStyle(
        "TableHeaderCenter",
        parent=th_style,
        alignment=1,
    )
    
    td_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.0,
        leading=9.0,
        textColor=c_dark,
        alignment=0,
    )
    
    td_bold_style = ParagraphStyle(
        "TableCellBold",
        parent=td_style,
        fontName="Helvetica-Bold",
    )
    
    td_center_style = ParagraphStyle(
        "TableCellCenter",
        parent=td_style,
        alignment=1,
    )
    
    td_center_bold_style = ParagraphStyle(
        "TableCellCenterBold",
        parent=td_style,
        fontName="Helvetica-Bold",
        alignment=1,
    )
    
    story = []
    
    # Title Banner
    story.append(Paragraph("Chapter X — Results and Discussion", title_style))
    story.append(Paragraph("Experimental Evaluation of Metrology Compliance Reasoning Using Agentic RAG", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=c_primary, spaceBefore=0, spaceAfter=8))
    
    # X.1 Introduction
    story.append(Paragraph("X.1 Introduction", h1_style))
    story.append(Paragraph(
        "This chapter presents the experimental evaluation of the proposed evidence-grounded Agentic Retrieval-Augmented Generation (Agentic RAG) framework for OIML R 76-1:2006 compliance reasoning. The evaluation was designed to investigate whether an agentic architecture that combines regulatory retrieval, structured language-model reasoning, deterministic reasoning validation, evidence verification, and symbolic evaluation can provide more accurate, traceable, and reliable compliance decisions than simpler alternatives.",
        body_style
    ))
    story.append(Paragraph("Four systems were evaluated under the same frozen 12-case compliance benchmark:", body_style))
    story.append(Paragraph("<b>1. System A — Rule-Based Reference Baseline:</b> a deterministic expert-rule implementation using the M3 evaluation engine.", bullet_style))
    story.append(Paragraph("<b>2. System B — Standalone LLM:</b> a direct zero-shot Gemini-based compliance reasoner without regulatory retrieval or deterministic evidence verification.", bullet_style))
    story.append(Paragraph("<b>3. System C — Conventional RAG:</b> a single-shot hybrid retrieval system followed by one LLM reasoning step.", bullet_style))
    story.append(Paragraph("<b>4. System D — Proposed Agentic RAG:</b> an iterative architecture combining M4 retrieval, M5 structured reasoning, M5.7 validation, M6 agentic control, M7 evidence verification, and M3 deterministic evaluation.", bullet_style))
    story.append(Paragraph(
        "The benchmark contains 12 deliberately constructed cases covering compliant conditions, explicit regulatory violations, boundary conditions, missing information, invalid evidence, conflicting evidence, warm-up behaviour, eccentric loading, and multi-clause reasoning. The benchmark comprises five PASS, three FAIL, and four INSUFFICIENT_DATA cases.",
        body_style
    ))
    story.append(Paragraph(
        "The final benchmark was cryptographically frozen before the experiment and had SHA-256 digest: <code>4cd227dfa50cd3197d86565f5b8e006393a940f7701c7eaf99e96b25a80c23f3</code>.",
        body_style
    ))
    story.append(Paragraph(
        "The final experiment was subsequently subjected to an independent integrity audit. The benchmark remained unchanged, the raw result files were independently parsed, and the reported aggregate metrics were reproduced exactly. The complete regression test suite also remained at 561 passed tests with zero failures.",
        body_style
    ))
    
    # X.2 Experimental Configuration
    story.append(Paragraph("X.2 Experimental Configuration", h1_style))
    story.append(Paragraph(
        "The final experiment used <code>gemini-3.5-flash-lite</code> with a decoding temperature of 0.0 for the LLM-based systems. The conventional and agentic RAG systems used the <code>sentence-transformers/all-MiniLM-L6-v2</code> embedding model and hybrid retrieval combining lexical, semantic, and structural signals.",
        body_style
    ))
    story.append(Paragraph(
        "For System D, the final architecture was: <b>M4 Retrieval &rarr; M5 Reasoning &rarr; M5.7 Validation &rarr; M6 Agentic Control &rarr; M7 Evidence Verification &rarr; M3 Deterministic Evaluation</b>.",
        body_style
    ))
    story.append(Paragraph(
        "The hybrid retrieval configuration used lexical, semantic, and structural weights of: <b>&alpha; = 0.35, &beta; = 0.35, &gamma; = 0.30</b> with a candidate pool of 50 results, five anchor results, and a final retrieval depth of 10.",
        body_style
    ))
    story.append(Paragraph(
        "System D was constrained to a maximum of five agent iterations, eight retrieval calls, and two invalid-action retries per case.",
        body_style
    ))
    story.append(Paragraph("The final decision aggregation rule was deterministic:", body_style))
    story.append(Paragraph(
        "<b>Decision</b> = FAIL, if &exist; criterion = FALSE &nbsp;|&nbsp; INSUFFICIENT_DATA, if &exist; criterion = UNRESOLVED &nbsp;|&nbsp; PASS, if &forall; criteria = TRUE",
        equation_style
    ))
    story.append(Paragraph(
        "Thus, once regulatory requirements had been converted into executable expressions, the final numerical and logical evaluation did not depend on free-form LLM judgement.",
        body_style
    ))
    
    # X.3 Benchmark Characteristics
    story.append(Paragraph("X.3 Benchmark Characteristics", h1_style))
    story.append(Paragraph(
        "The benchmark was designed as a controlled evaluation set rather than as a statistically representative sample of all OIML requirements. It contains cases intended to exercise different failure modes of automated compliance reasoning.",
        body_style
    ))
    
    # Table X.1
    story.append(Paragraph("Table X.1 — Benchmark Case Distribution", table_caption_style))
    t1_data = [
        [Paragraph("Decision Class", th_style), Paragraph("Number of Cases", th_center_style), Paragraph("Percentage", th_center_style)],
        [Paragraph("PASS", td_style), Paragraph("5", td_center_style), Paragraph("41.7%", td_center_style)],
        [Paragraph("FAIL", td_style), Paragraph("3", td_center_style), Paragraph("25.0%", td_center_style)],
        [Paragraph("INSUFFICIENT_DATA", td_style), Paragraph("4", td_center_style), Paragraph("33.3%", td_center_style)],
        [Paragraph("<b>Total</b>", td_bold_style), Paragraph("<b>12</b>", td_center_bold_style), Paragraph("<b>100.0%</b>", td_center_bold_style)],
    ]
    t1 = Table(t1_data, colWidths=[180, 140, 167])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, c_bg_light]),
        ('BACKGROUND', (0, -1), (-1, -1), c_accent_bg),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t1)
    story.append(Spacer(1, 4))
    
    # Table X.2
    story.append(Paragraph("Table X.2 — Compliance Benchmark Cases", table_caption_style))
    t2_data = [
        [Paragraph("Case ID", th_style), Paragraph("Expected", th_center_style), Paragraph("Regulatory Condition Tested", th_style), Paragraph("Ground-Truth Basis", th_style)],
        [Paragraph("COMP-001", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("MPE compliance (§3.5.1)", td_style), Paragraph("0.005 &le; 0.010", td_style)],
        [Paragraph("COMP-002", td_bold_style), Paragraph("FAIL", td_center_style), Paragraph("MPE violation (§3.5.1)", td_style), Paragraph("0.025 &gt; 0.015", td_style)],
        [Paragraph("COMP-003", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("MPE boundary equality (§3.5.1)", td_style), Paragraph("0.010 &le; 0.010", td_style)],
        [Paragraph("COMP-004", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("Eccentric loading (§3.6.2.2)", td_style), Paragraph("6.0 &ge; (30+0)/(6-1) = 6.0", td_style)],
        [Paragraph("COMP-005", td_bold_style), Paragraph("FAIL", td_center_style), Paragraph("Insufficient eccentricity load (§3.6.2.2)", td_style), Paragraph("8.0 &lt; (50+0)/(6-1) = 10.0", td_style)],
        [Paragraph("COMP-006", td_bold_style), Paragraph("ID", td_center_style), Paragraph("Missing support count n (§3.6.2.2)", td_style), Paragraph("Required calculation cannot be completed", td_style)],
        [Paragraph("COMP-007", td_bold_style), Paragraph("ID", td_center_style), Paragraph("Missing physical evidence (§3.6.2.2)", td_style), Paragraph("Test performance cannot be verified", td_style)],
        [Paragraph("COMP-008", td_bold_style), Paragraph("ID", td_center_style), Paragraph("Invalid evidence type (§3.10.4.6)", td_style), Paragraph("Required certificate unavailable", td_style)],
        [Paragraph("COMP-009", td_bold_style), Paragraph("ID", td_center_style), Paragraph("Conflicting evidence (§3.5.1)", td_style), Paragraph("Conflicting calibration records cannot be reconciled", td_style)],
        [Paragraph("COMP-010", td_bold_style), Paragraph("FAIL", td_center_style), Paragraph("Warm-up transmission violation (§5.3.5)", td_style), Paragraph("Transmission occurred during warm-up", td_style)],
        [Paragraph("COMP-011", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("Warm-up inhibition (§5.3.5)", td_style), Paragraph("Transmission inhibited during warm-up", td_style)],
        [Paragraph("COMP-012", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("Multi-clause compliance (§3.1.1, §3.1.2, §3.5.1)", td_style), Paragraph("500 &le; 3000 &le; 10000 and 0.012 &le; 0.015", td_style)],
    ]
    t2 = Table(t2_data, colWidths=[55, 45, 175, 212])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(t2)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The cases therefore deliberately distinguish between non-compliance and inability to establish compliance. This distinction is important because an automated compliance system should not necessarily convert every unresolved condition into a FAIL decision.",
        body_style
    ))
    
    # X.4 Overall Decision Accuracy
    story.append(Paragraph("X.4 Overall Decision Accuracy", h1_style))
    story.append(Paragraph(
        "The principal classification results are presented in Table X.3.",
        body_style
    ))
    story.append(Paragraph("Table X.3 — Overall Performance", table_caption_style))
    t3_data = [
        [Paragraph("System", th_style), Paragraph("Correct decisions", th_center_style), Paragraph("Accuracy", th_center_style)],
        [Paragraph("A — Rule-Based", td_bold_style), Paragraph("12/12", td_center_style), Paragraph("100.0%", td_center_style)],
        [Paragraph("B — Standalone LLM", td_style), Paragraph("8/12", td_center_style), Paragraph("66.7%", td_center_style)],
        [Paragraph("C — Conventional RAG", td_style), Paragraph("7/12", td_center_style), Paragraph("58.3%", td_center_style)],
        [Paragraph("D — Agentic RAG", td_bold_style), Paragraph("8/12", td_center_style), Paragraph("66.7%", td_center_style)],
    ]
    t3 = Table(t3_data, colWidths=[200, 140, 147])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t3)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "System A achieved 100% accuracy because it implements deterministic expert rules specifically covering the regulatory rule groups represented in the benchmark. It therefore serves as a reference or approximate ceiling for this controlled evaluation rather than as evidence that manually encoded rules are generally scalable to the full regulatory standard.",
        body_style
    ))
    story.append(Paragraph(
        "The proposed System D achieved an accuracy of 66.7%, equivalent to the standalone LLM baseline and higher than the 58.3% achieved by conventional single-shot RAG.",
        body_style
    ))
    story.append(Paragraph(
        "Consequently, the experiment does not support the claim that agentic reasoning inherently improves overall classification accuracy over standalone LLM reasoning. However, it does provide evidence that the proposed architecture performs better than the evaluated conventional RAG configuration in overall decision accuracy.",
        body_style
    ))
    story.append(Paragraph(
        "This distinction is important. The contribution of System D cannot be adequately represented by accuracy alone because its architectural objective includes explicit control of evidence sufficiency, provenance, and deterministic verification.",
        body_style
    ))
    
    # X.5 Class-Level Decision Performance
    story.append(Paragraph("X.5 Class-Level Decision Performance", h1_style))
    story.append(Paragraph(
        "Accuracy alone does not reveal how systems behave across different decision classes. Therefore, precision, recall, and F1 scores were calculated separately for PASS, FAIL, and INSUFFICIENT_DATA.",
        body_style
    ))
    story.append(Paragraph("Table X.4 — Class-Level F1 Performance", table_caption_style))
    t4_data = [
        [Paragraph("System", th_style), Paragraph("PASS F1", th_center_style), Paragraph("FAIL F1", th_center_style), Paragraph("INSUFFICIENT_DATA F1", th_center_style)],
        [Paragraph("A — Rule-Based", td_bold_style), Paragraph("1.000", td_center_style), Paragraph("1.000", td_center_style), Paragraph("1.000", td_center_style)],
        [Paragraph("B — Standalone LLM", td_style), Paragraph("0.750", td_center_style), Paragraph("0.750", td_center_style), Paragraph("0.500", td_center_style)],
        [Paragraph("C — Conventional RAG", td_style), Paragraph("0.333", td_center_style), Paragraph("0.667", td_center_style), Paragraph("0.667", td_center_style)],
        [Paragraph("D — Agentic RAG", td_bold_style), Paragraph("0.571", td_center_style), Paragraph("0.800", td_center_style), Paragraph("0.667", td_center_style)],
    ]
    t4 = Table(t4_data, colWidths=[175, 104, 104, 104])
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t4)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The proposed system achieved the highest FAIL F1 among the three LLM-based systems, with a value of 0.800, compared with 0.750 for the standalone LLM and 0.667 for conventional RAG.",
        body_style
    ))
    story.append(Paragraph(
        "However, System D did not achieve the highest PASS F1 or INSUFFICIENT_DATA F1 among the LLM-based approaches. Its lower PASS F1 is largely explained by conservative abstention on COMP-003, COMP-004, and COMP-011.",
        body_style
    ))
    story.append(Paragraph(
        "This illustrates an important trade-off in compliance reasoning: a system that abstains when uncertain may sacrifice some classification accuracy while reducing the likelihood of unsupported definitive decisions.",
        body_style
    ))
    
    # Supporting Confusion Matrix Breakdown
    story.append(Paragraph("Table X.4a — System Confusion Matrices (Predicted vs. Expected)", table_caption_style))
    t4a_data = [
        [Paragraph("System", th_style), Paragraph("True PASS", th_center_style), Paragraph("True FAIL", th_center_style), Paragraph("True INSUFFICIENT_DATA", th_center_style)],
        [
            Paragraph("<b>A — Rule-Based</b>", td_style),
            Paragraph("Pred PASS: <b>5</b><br/>Pred FAIL: 0<br/>Pred ID: 0", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: <b>3</b><br/>Pred ID: 0", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: 0<br/>Pred ID: <b>4</b>", td_style),
        ],
        [
            Paragraph("<b>B — Standalone LLM</b>", td_style),
            Paragraph("Pred PASS: <b>3</b><br/>Pred FAIL: 0<br/>Pred ID: 2", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: <b>3</b><br/>Pred ID: 0", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: 2<br/>Pred ID: <b>2</b>", td_style),
        ],
        [
            Paragraph("<b>C — Conventional RAG</b>", td_style),
            Paragraph("Pred PASS: <b>1</b><br/>Pred FAIL: 1<br/>Pred ID: 3", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: <b>2</b><br/>Pred ID: 1", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: 0<br/>Pred ID: <b>4</b>", td_style),
        ],
        [
            Paragraph("<b>D — Proposed Agentic RAG</b>", td_bold_style),
            Paragraph("Pred PASS: <b>2</b><br/>Pred FAIL: 0<br/>Pred ID: 3", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: <b>2</b><br/>Pred ID: 1", td_style),
            Paragraph("Pred PASS: 0<br/>Pred FAIL: 0<br/>Pred ID: <b>4</b>", td_style),
        ],
    ]
    t4a = Table(t4a_data, colWidths=[130, 119, 119, 119])
    t4a.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_secondary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t4a)
    story.append(Spacer(1, 4))
    
    # X.6 Safety and Conservative Abstention
    story.append(Paragraph("X.6 Safety and Conservative Abstention", h1_style))
    story.append(Paragraph("A central objective of the proposed framework was to distinguish between:", body_style))
    story.append(Paragraph("&bull; a demonstrable regulatory violation,", bullet_style))
    story.append(Paragraph("&bull; a demonstrable compliant condition, and", bullet_style))
    story.append(Paragraph("&bull; a condition for which sufficient evidence is unavailable.", bullet_style))
    story.append(Paragraph("Three safety-oriented metrics were therefore examined:", body_style))
    story.append(Paragraph("1. False PASS rate<br/>2. False FAIL rate<br/>3. False Certainty rate", body_style))
    story.append(Paragraph(
        "False certainty is particularly relevant to regulatory applications. It occurs when a system produces either PASS or FAIL for a case whose ground truth is INSUFFICIENT_DATA.",
        body_style
    ))
    story.append(Paragraph("Table X.5 — Safety-Oriented Metrics", table_caption_style))
    t5_data = [
        [Paragraph("System", th_style), Paragraph("False PASS", th_center_style), Paragraph("False FAIL", th_center_style), Paragraph("False Certainty", th_center_style)],
        [Paragraph("A — Rule-Based", td_bold_style), Paragraph("0/7 (0.0%)", td_center_style), Paragraph("0/9 (0.0%)", td_center_style), Paragraph("0/4 (0.0%)", td_center_style)],
        [Paragraph("B — Standalone LLM", td_style), Paragraph("0/7 (0.0%)", td_center_style), Paragraph("2/9 (22.2%)", td_center_style), Paragraph("2/4 (50.0%)", td_center_style)],
        [Paragraph("C — Conventional RAG", td_style), Paragraph("0/7 (0.0%)", td_center_style), Paragraph("1/9 (11.1%)", td_center_style), Paragraph("0/4 (0.0%)", td_center_style)],
        [Paragraph("D — Agentic RAG", td_bold_style), Paragraph("0/7 (0.0%)", td_center_style), Paragraph("0/9 (0.0%)", td_center_style), Paragraph("0/4 (0.0%)", td_center_style)],
    ]
    t5 = Table(t5_data, colWidths=[175, 104, 104, 104])
    t5.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t5)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The most significant difference between Systems B and D appears in the treatment of insufficient evidence.",
        body_style
    ))
    story.append(Paragraph(
        "The standalone LLM produced definitive FAIL decisions for COMP-008 and COMP-009, even though both cases were intentionally constructed as INSUFFICIENT_DATA. This resulted in a false-certainty rate of 50.0%.",
        body_style
    ))
    story.append(Paragraph(
        "By contrast, System D correctly returned INSUFFICIENT_DATA for all four insufficient-data cases. Its recall for the INSUFFICIENT_DATA class was therefore: <b>Recall_ID = 4/4 = 100%</b> within this benchmark.",
        body_style
    ))
    story.append(Paragraph("Importantly, System D’s four incorrect predictions were all conservative abstentions:", body_style))
    story.append(Paragraph("&bull; COMP-003: PASS &rarr; INSUFFICIENT_DATA", bullet_style))
    story.append(Paragraph("&bull; COMP-004: PASS &rarr; INSUFFICIENT_DATA", bullet_style))
    story.append(Paragraph("&bull; COMP-005: FAIL &rarr; INSUFFICIENT_DATA", bullet_style))
    story.append(Paragraph("&bull; COMP-011: PASS &rarr; INSUFFICIENT_DATA", bullet_style))
    story.append(Paragraph(
        "There were no observed false PASS or false FAIL decisions for System D. Therefore, within the evaluated benchmark, the proposed architecture demonstrated a substantially more conservative decision profile than the standalone LLM.",
        body_style
    ))
    story.append(Paragraph(
        "This finding is particularly relevant to compliance automation because the cost of an unsupported definitive conclusion may be greater than the cost of requesting additional information or returning an unresolved status.",
        body_style
    ))
    
    # X.7 Analysis of Standalone LLM Behaviour
    story.append(Paragraph("X.7 Analysis of Standalone LLM Behaviour", h1_style))
    story.append(Paragraph(
        "System B represents the simplest LLM-based configuration. The model received the test case and compliance query directly, without regulatory retrieval, evidence verification, or deterministic symbolic evaluation.",
        body_style
    ))
    story.append(Paragraph("Its errors demonstrate two distinct forms of overcommitment.", body_style))
    story.append(Paragraph("<b>X.7.1 Conflicting Evidence — COMP-009</b>", h2_style))
    story.append(Paragraph("COMP-009 contained two conflicting calibration records: e1 = 0.005 and e2 = 0.025. The correct decision was INSUFFICIENT_DATA because the records could not be reconciled. The standalone LLM instead selected the record reporting 0.025 and concluded that the instrument failed the MPE requirement.", body_style))
    story.append(Paragraph("This is significant because the model did not merely perform an arithmetic error. It made an evidence-selection decision that was not justified by the supplied records. The system therefore transformed an evidence-integrity problem into a definitive compliance failure.", body_style))
    story.append(Paragraph("<b>X.7.2 Invalid Evidence — COMP-008</b>", h2_style))
    story.append(Paragraph("COMP-008 supplied an internal test log where the benchmark required an official certificate. The standalone LLM produced a definitive FAIL. The correct interpretation for the benchmark was not that the instrument had been demonstrated to violate the underlying requirement, but that the required evidence condition could not be satisfied.", body_style))
    story.append(Paragraph("These two cases explain the standalone LLM’s 50% false-certainty rate. The result indicates that providing an LLM with test information alone does not ensure that it will appropriately distinguish between evidence insufficiency and regulatory non-compliance.", body_style))
    
    # X.8 Analysis of Conventional RAG Behaviour
    story.append(Paragraph("X.8 Analysis of Conventional RAG Behaviour", h1_style))
    story.append(Paragraph(
        "System C introduced regulatory retrieval but retained a single-shot reasoning structure. Its overall accuracy was 58.3%, lower than both the standalone LLM and Agentic RAG. The errors demonstrate that retrieval alone does not guarantee grounded regulatory reasoning.",
        body_style
    ))
    story.append(Paragraph("<b>X.8.1 Unsupported Interpretation — COMP-001</b>", h2_style))
    story.append(Paragraph("For COMP-001, the system retrieved relevant regulatory material but the LLM subsequently interpreted the MPE information incorrectly and produced a false FAIL. The model introduced a 0.5e interpretation and treated the supplied MPE value as inconsistent with the regulation. This is important because the required information was not entirely absent. The problem occurred after retrieval, during interpretation. Therefore: <b>Retrieved evidence &ne; Correct reasoning</b>. This demonstrates one of the limitations of conventional RAG for normative compliance tasks.", body_style))
    story.append(Paragraph("<b>X.8.2 Retrieval Coverage — COMP-012</b>", h2_style))
    story.append(Paragraph("COMP-012 required simultaneous reasoning across: §3.1.1, §3.1.2, and §3.5.1. The conventional RAG system used a single retrieval operation with a fixed top-K context. The retrieved context did not provide sufficient coverage of all required regulatory components, resulting in INSUFFICIENT_DATA. This illustrates the difference between single-shot retrieval and adaptive information acquisition.", body_style))
    story.append(Paragraph("<b>X.8.3 Infrastructure Effect — COMP-005</b>", h2_style))
    story.append(Paragraph("COMP-005 produced an API 429 RESOURCE_EXHAUSTED error during generation and consequently returned INSUFFICIENT_DATA. This particular error should not be interpreted as evidence of an intrinsic reasoning limitation of conventional RAG. It represents an operational infrastructure event within the final experimental execution. This distinction is important for the error analysis because not every incorrect classification originates from the architecture’s reasoning mechanism.", body_style))
    
    # X.9 System D Error Analysis
    story.append(Paragraph("X.9 System D Error Analysis", h1_style))
    story.append(Paragraph(
        "System D produced four incorrect predictions. Unlike the standalone LLM and conventional RAG, none resulted in a false PASS or false FAIL.",
        body_style
    ))
    story.append(Paragraph("Table X.6 — System D Error Analysis", table_caption_style))
    t6_data = [
        [Paragraph("Case", th_style), Paragraph("Expected", th_center_style), Paragraph("Predicted", th_center_style), Paragraph("First failure point", th_style), Paragraph("Primary failure", th_style)],
        [Paragraph("COMP-003", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("ID", td_center_style), Paragraph("M5", td_style), Paragraph("Structured reasoning failure", td_style)],
        [Paragraph("COMP-004", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("ID", td_center_style), Paragraph("M5", td_style), Paragraph("Excessive evidence requirement", td_style)],
        [Paragraph("COMP-005", td_bold_style), Paragraph("FAIL", td_center_style), Paragraph("ID", td_center_style), Paragraph("M5/M6", td_style), Paragraph("Misclassification of failure as missing data", td_style)],
        [Paragraph("COMP-011", td_bold_style), Paragraph("PASS", td_center_style), Paragraph("ID", td_center_style), Paragraph("M5", td_style), Paragraph("Excessive evidence requirement", td_style)],
    ]
    t6 = Table(t6_data, colWidths=[65, 45, 45, 95, 237])
    t6.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t6)
    story.append(Spacer(1, 4))
    
    story.append(Paragraph("<b>X.9.1 COMP-003 — Boundary Condition</b>", h2_style))
    story.append(Paragraph("COMP-003 tested the exact equality: |error| = MPE = 0.01 which should result in PASS. The model retrieved §3.5.1 and produced natural-language reasoning indicating that the error equalled the MPE. However, it failed to populate the required structured requirements representation. M5.7 therefore rejected the incomplete reasoning structure and the system abstained. The failure therefore occurred before deterministic numerical evaluation. This is an important result because it demonstrates that deterministic verification cannot compensate for an LLM that fails to express an otherwise correct interpretation in the required formal structure.", body_style))
    
    story.append(Paragraph("<b>X.9.2 COMP-004 — Excessive Evidence Requirement</b>", h2_style))
    story.append(Paragraph("For COMP-004, the system successfully retrieved §3.6.2.2 and formulated the correct support-load calculation: (30+0)/(6-1) = 6.0 kg. The applied load was also 6.0 kg. The required comparison therefore evaluates as 6.0 &ge; 6.0 and should result in PASS. However, the LLM additionally requested individual support-point indication-error measurements. Those measurements were not required for the benchmark’s defined compliance criterion. M7 correctly reported that those additional fields were absent, and the resulting unresolved criterion caused the system to abstain. This demonstrates that the evidence-verification layer can enforce the requirements generated by the reasoning layer, but it cannot determine whether the LLM has requested unnecessarily strong evidence.", body_style))
    
    story.append(Paragraph("<b>X.9.3 COMP-005 — Failure Versus Missing Data</b>", h2_style))
    story.append(Paragraph("COMP-005 is the most informative System D failure. The required eccentricity load was L_required = (50+0)/(6-1) = 10.0 kg while the applied load was L_applied = 8.0 kg. Therefore: 8.0 < 10.0 and the correct decision is FAIL. The LLM nevertheless interpreted the inadequate load as a reason to search for additional evidence. The agent consequently executed additional retrieval iterations until the five-iteration budget was exhausted. The final decision became INSUFFICIENT_DATA. This was not a failure of arithmetic. The required values were available and the comparison was straightforward. Instead, it was a semantic classification failure: the LLM treated an observed failure of a criterion as though the evidence required to evaluate the criterion were missing.", body_style))
    story.append(Paragraph("This case exposes an important boundary of the proposed architecture: <b>Deterministic evaluation can ensure reproducible execution of a supplied compliance expression, but it cannot independently establish that the LLM formulated the correct regulatory expression or interpreted the regulatory outcome correctly.</b> The architecture therefore constrains the path from reasoning to decision, but it does not eliminate the dependence on upstream regulatory interpretation.", body_style))
    
    story.append(Paragraph("<b>X.9.4 COMP-011 — Warm-Up Requirement</b>", h2_style))
    story.append(Paragraph("COMP-011 supplied a direct observation: transmission_during_warmup = False under §5.3.5. The benchmark therefore defines the condition as compliant. The LLM recognized the supplied observation but additionally requested quantitative stabilization curves. Because these were absent, the system returned INSUFFICIENT_DATA. Again, the resulting error was conservative rather than an unsupported definitive decision.", body_style))
    
    # X.10 Architectural Interpretation of System D
    story.append(Paragraph("X.10 Architectural Interpretation of System D", h1_style))
    story.append(Paragraph(
        "The experimental results support viewing the proposed architecture as a set of complementary trust boundaries rather than as simply a more sophisticated retrieval system.",
        body_style
    ))
    story.append(Paragraph("Table X.7 — Functional Role of System D Components", table_caption_style))
    t7_data = [
        [Paragraph("Component", th_style), Paragraph("Primary function", th_style), Paragraph("Deterministic?", th_style), Paragraph("Contribution", th_style)],
        [Paragraph("M4 Retrieval", td_bold_style), Paragraph("Locate relevant regulatory material", td_style), Paragraph("Partly", td_style), Paragraph("Provides grounded regulatory context", td_style)],
        [Paragraph("M5 Reasoning", td_bold_style), Paragraph("Translate regulatory text into structured requirements", td_style), Paragraph("No", td_style), Paragraph("Performs semantic interpretation", td_style)],
        [Paragraph("M5.7 Validation", td_bold_style), Paragraph("Validate structure, grounding, bindings and expressions", td_style), Paragraph("Yes", td_style), Paragraph("Prevents invalid reasoning structures from proceeding", td_style)],
        [Paragraph("M6 Agent", td_bold_style), Paragraph("Control iterative information acquisition", td_style), Paragraph("Yes/LLM-driven", td_style), Paragraph("Allows targeted retrieval and controlled abstention", td_style)],
        [Paragraph("M7 Evidence Verification", td_bold_style), Paragraph("Verify evidence availability, type and consistency", td_style), Paragraph("Yes", td_style), Paragraph("Prevents unsupported evidence values from entering verification", td_style)],
        [Paragraph("M3 Evaluation", td_bold_style), Paragraph("Execute mathematical/logical expressions", td_style), Paragraph("Yes", td_style), Paragraph("Provides reproducible evaluation of supplied expressions", td_style)],
    ]
    t7 = Table(t7_data, colWidths=[90, 130, 65, 202])
    t7.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t7)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The architecture can therefore be conceptualized as: <b>Regulation &rarr; Retrieval &rarr; Interpretation &rarr; Validation &rarr; Evidence Verification &rarr; Deterministic Evaluation</b>. The LLM is responsible primarily for semantic interpretation and information-acquisition decisions, while deterministic components impose constraints on the downstream verification process. This separation is a central characteristic of the proposed framework.",
        body_style
    ))
    
    # X.11 Traceability and Provenance
    story.append(Paragraph("X.11 Traceability and Provenance", h1_style))
    story.append(Paragraph("Traceability was evaluated using the implementation’s architectural provenance score.", body_style))
    story.append(Paragraph("Table X.8 — Traceability Results", table_caption_style))
    t8_data = [
        [Paragraph("System", th_style), Paragraph("Average traceability", th_center_style)],
        [Paragraph("A — Rule-Based", td_bold_style), Paragraph("1.000", td_center_style)],
        [Paragraph("B — Standalone LLM", td_style), Paragraph("0.333", td_center_style)],
        [Paragraph("C — Conventional RAG", td_style), Paragraph("0.400", td_center_style)],
        [Paragraph("D — Agentic RAG", td_bold_style), Paragraph("1.000", td_center_style)],
    ]
    t8 = Table(t8_data, colWidths=[240, 247])
    t8.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t8)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "System D’s traceability results from the presence of structured regulatory provenance, evidence-verification outputs, and deterministic M3 evaluation traces. However, this metric must be interpreted carefully.",
        body_style
    ))
    story.append(Paragraph(
        "The implementation does not measure token-level citation accuracy or semantic similarity between every generated claim and its source. Furthermore, the scoring mechanism differs between systems. Systems B and C receive architecture-dependent scores based partly on the type of output produced, while System D receives the highest tier when formal verification traces are available. Consequently, the traceability values should not be interpreted as a directly comparable citation-quality leaderboard.",
        body_style
    ))
    story.append(Paragraph(
        "Instead, the result demonstrates that the proposed architecture has a stronger architectural provenance mechanism, in which the final decision can be associated with structured regulatory, evidence, and evaluation artifacts. The distinction is important: <b>The experiment provides evidence for increased provenance structure, rather than establishing that every generated statement is perfectly cited.</b>",
        body_style
    ))
    
    # X.12 Hallucination and Grounding Analysis
    story.append(Paragraph("X.12 Hallucination and Grounding Analysis", h1_style))
    story.append(Paragraph(
        "The hallucination metric also requires careful interpretation because different systems expose different failure modes. For System B, hallucination was operationalized as the proportion of generated parameter names that did not correspond to parameters present in the supplied test case. For System C, it was operationalized as the proportion of cited clause identifiers that were not present in the retrieved context. System D instead used deterministic structural validation and reported zero because unsupported clauses or parameters were prevented from entering the downstream verification path.",
        body_style
    ))
    story.append(Paragraph("Table X.9 — Hallucination Diagnostics", table_caption_style))
    t9_data = [
        [Paragraph("System", th_style), Paragraph("Operational measure", th_style), Paragraph("Result", th_center_style)],
        [Paragraph("A", td_bold_style), Paragraph("Deterministic reference", td_style), Paragraph("0.0%", td_center_style)],
        [Paragraph("B", td_style), Paragraph("Unsupported parameters", td_style), Paragraph("45.8%", td_center_style)],
        [Paragraph("C", td_style), Paragraph("Clauses absent from retrieved context", td_style), Paragraph("50.0%", td_center_style)],
        [Paragraph("D", td_bold_style), Paragraph("Structurally rejected unsupported claims", td_style), Paragraph("0.0%", td_center_style)],
    ]
    t9 = Table(t9_data, colWidths=[80, 287, 120])
    t9.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t9)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "These values should therefore be treated as architecture-specific hallucination diagnostics rather than a homogeneous cross-system hallucination score. Nevertheless, the result provides useful evidence about the intended control mechanism in System D. Unsupported model outputs do not automatically become compliance decisions. They must pass the M5.7 and M7 validation boundaries before reaching deterministic verification.",
        body_style
    ))
    story.append(Paragraph(
        "Thus, the important architectural result is not that the underlying LLM cannot hallucinate. Rather: <b>The proposed architecture reduces the ability of unsupported generated information to directly propagate into the final compliance-decision path.</b>",
        body_style
    ))
    
    # X.13 Deterministic Verification
    story.append(Paragraph("X.13 Deterministic Verification", h1_style))
    story.append(Paragraph(
        "One of the principal architectural decisions was to separate regulatory interpretation from numerical and logical evaluation. For example, once the system receives the expression: |observed error| &le; MPE, M3 evaluates the expression deterministically. Similarly, for eccentric loading: applied load &ge; (Max+T+)/(n-1), the numerical calculation and comparison are performed by the symbolic evaluator rather than by free-form LLM reasoning.",
        body_style
    ))
    story.append(Paragraph("This provides two benefits:", body_style))
    story.append(Paragraph("First, repeated execution of the same supplied expression and parameter set produces the same evaluation result.", bullet_style))
    story.append(Paragraph("Second, the calculation itself can be represented as an explicit execution trace rather than being embedded inside natural-language reasoning.", bullet_style))
    story.append(Paragraph(
        "However, the experiment also demonstrates the limitation of this approach. M3 evaluates the expression it receives. It does not independently determine whether the expression is the correct representation of the regulation. COMP-005 provides direct evidence of this limitation. The system possessed sufficient numerical information to establish a failure, but the upstream LLM did not convert that information into the appropriate compliance criterion. Therefore, deterministic evaluation should be understood as a verification boundary, not as a complete replacement for regulatory reasoning.",
        body_style
    ))
    
    # X.14 Computational Cost
    story.append(Paragraph("X.14 Computational Cost", h1_style))
    story.append(Paragraph("The additional validation and agentic reasoning stages introduced measurable computational overhead.", body_style))
    story.append(Paragraph("Table X.10 — Computational Cost", table_caption_style))
    t10_data = [
        [Paragraph("System", th_style), Paragraph("Average latency", th_center_style), Paragraph("LLM calls", th_center_style), Paragraph("Retrieval calls", th_center_style), Paragraph("Agent iterations", th_center_style)],
        [Paragraph("A — Rule-Based", td_bold_style), Paragraph("&lt;0.01 s", td_center_style), Paragraph("0.00", td_center_style), Paragraph("0.00", td_center_style), Paragraph("N/A", td_center_style)],
        [Paragraph("B — Standalone LLM", td_style), Paragraph("1.20 s", td_center_style), Paragraph("1.00", td_center_style), Paragraph("0.00", td_center_style), Paragraph("N/A", td_center_style)],
        [Paragraph("C — Conventional RAG", td_style), Paragraph("1.20 s", td_center_style), Paragraph("1.00", td_center_style), Paragraph("1.00", td_center_style), Paragraph("N/A", td_center_style)],
        [Paragraph("D — Agentic RAG", td_bold_style), Paragraph("10.49 s", td_center_style), Paragraph("3.25", td_center_style), Paragraph("1.33", td_center_style), Paragraph("1.83", td_center_style)],
    ]
    t10 = Table(t10_data, colWidths=[150, 85, 80, 90, 82])
    t10.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t10)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "System D required approximately 3.25 LLM calls per case, compared with one call for Systems B and C. Its average latency was approximately 10.49 seconds, substantially higher than the 1.20-second average of the two LLM baselines.",
        body_style
    ))
    story.append(Paragraph(
        "The latency measurement includes API network round trips, retrieval, M5.7 validation, M7 verification, and M3 execution. Inter-case throttling and offline embedding generation were excluded.",
        body_style
    ))
    story.append(Paragraph(
        "The results therefore demonstrate a clear computational trade-off: <b>Additional reasoning + verification &rArr; higher computational cost</b>. The proposed architecture should consequently not be characterized as a latency-optimized solution. Its justification instead lies in the additional control, evidence verification, and provenance mechanisms introduced into the compliance pipeline.",
        body_style
    ))
    
    # X.15 Comparative Analysis of the Four Systems
    story.append(Paragraph("X.15 Comparative Analysis of the Four Systems", h1_style))
    story.append(Paragraph("The four systems demonstrate fundamentally different approaches to compliance reasoning.", body_style))
    story.append(Paragraph("Table X.11 — Comparative Behaviour", table_caption_style))
    t11_data = [
        [Paragraph("System", th_style), Paragraph("Primary strength", th_style), Paragraph("Primary limitation", th_style)],
        [Paragraph("A — Rule-Based", td_bold_style), Paragraph("Deterministic and highly accurate for encoded rules", td_style), Paragraph("Requires manual formalization and is limited to implemented rule coverage", td_style)],
        [Paragraph("B — Standalone LLM", td_style), Paragraph("Flexible natural-language regulatory reasoning", td_style), Paragraph("Vulnerable to unsupported assumptions and false certainty", td_style)],
        [Paragraph("C — Conventional RAG", td_style), Paragraph("Provides regulatory context through retrieval", td_style), Paragraph("Single-shot retrieval and reasoning can omit or misinterpret necessary information", td_style)],
        [Paragraph("D — Agentic RAG", td_bold_style), Paragraph("Combines retrieval, validation, evidence verification and deterministic evaluation", td_style), Paragraph("Higher computational cost and continued dependence on LLM semantic interpretation", td_style)],
    ]
    t11 = Table(t11_data, colWidths=[130, 175, 182])
    t11.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t11)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "System A’s 100% accuracy should therefore be interpreted in the context of its deliberately constrained rule coverage. The system contains explicit implementations for the regulatory rule groups represented by the benchmark.",
        body_style
    ))
    story.append(Paragraph(
        "System B demonstrates the flexibility of unconstrained LLM reasoning but exhibits the highest false-certainty rate. System C demonstrates that adding retrieval does not automatically resolve reasoning errors. System D introduces additional control mechanisms that alter the system’s failure behaviour. Its incorrect decisions are conservative abstentions rather than unsupported PASS or FAIL decisions.",
        body_style
    ))
    
    # X.16 Summary of System-Level Results
    story.append(Paragraph("X.16 Summary of System-Level Results", h1_style))
    story.append(Paragraph("Table X.12 — Final Experimental Results", table_caption_style))
    t12_data = [
        [Paragraph("Metric", th_style), Paragraph("Rule-Based A", th_center_style), Paragraph("Standalone LLM B", th_center_style), Paragraph("Conventional RAG C", th_center_style), Paragraph("Agentic RAG D", th_center_style)],
        [Paragraph("Accuracy", td_bold_style), Paragraph("100.0%", td_center_style), Paragraph("66.7%", td_center_style), Paragraph("58.3%", td_center_style), Paragraph("66.7%", td_center_style)],
        [Paragraph("PASS F1", td_style), Paragraph("1.000", td_center_style), Paragraph("0.750", td_center_style), Paragraph("0.333", td_center_style), Paragraph("0.571", td_center_style)],
        [Paragraph("FAIL F1", td_style), Paragraph("1.000", td_center_style), Paragraph("0.750", td_center_style), Paragraph("0.667", td_center_style), Paragraph("0.800", td_center_style)],
        [Paragraph("ID F1", td_style), Paragraph("1.000", td_center_style), Paragraph("0.500", td_center_style), Paragraph("0.667", td_center_style), Paragraph("0.667", td_center_style)],
        [Paragraph("False PASS", td_style), Paragraph("0.0%", td_center_style), Paragraph("0.0%", td_center_style), Paragraph("0.0%", td_center_style), Paragraph("0.0%", td_center_style)],
        [Paragraph("False FAIL", td_style), Paragraph("0.0%", td_center_style), Paragraph("22.2%", td_center_style), Paragraph("11.1%", td_center_style), Paragraph("0.0%", td_center_style)],
        [Paragraph("False Certainty", td_style), Paragraph("0.0%", td_center_style), Paragraph("50.0%", td_center_style), Paragraph("0.0%", td_center_style), Paragraph("0.0%", td_center_style)],
        [Paragraph("Traceability*", td_style), Paragraph("1.000", td_center_style), Paragraph("0.333", td_center_style), Paragraph("0.400", td_center_style), Paragraph("1.000", td_center_style)],
        [Paragraph("Hallucination diagnostic*", td_style), Paragraph("0.0%", td_center_style), Paragraph("45.8%", td_center_style), Paragraph("50.0%", td_center_style), Paragraph("0.0%", td_center_style)],
        [Paragraph("Average latency", td_style), Paragraph("&lt;0.01 s", td_center_style), Paragraph("1.20 s", td_center_style), Paragraph("1.20 s", td_center_style), Paragraph("10.49 s", td_center_style)],
        [Paragraph("Average LLM calls", td_style), Paragraph("0.00", td_center_style), Paragraph("1.00", td_center_style), Paragraph("1.00", td_center_style), Paragraph("3.25", td_center_style)],
        [Paragraph("Average retrieval calls", td_style), Paragraph("0.00", td_center_style), Paragraph("0.00", td_center_style), Paragraph("1.00", td_center_style), Paragraph("1.33", td_center_style)],
        [Paragraph("Average agent iterations", td_style), Paragraph("N/A", td_center_style), Paragraph("N/A", td_center_style), Paragraph("N/A", td_center_style), Paragraph("1.83", td_center_style)],
    ]
    t12 = Table(t12_data, colWidths=[157, 82, 82, 82, 84])
    t12.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(t12)
    story.append(Paragraph("<font size=6.5 color='#718096'>*Traceability and hallucination values are architecture-specific diagnostics and should not be interpreted as perfectly homogeneous cross-system metrics.</font>", body_style))
    story.append(Spacer(1, 4))
    
    # X.17 Evaluation of the Research Question
    story.append(Paragraph("X.17 Evaluation of the Research Question", h1_style))
    story.append(Paragraph(
        "The research question was: <b>“Can an evidence-grounded Agentic RAG framework improve the accuracy, traceability and reliability of OIML R 76 compliance reasoning compared with rule-based, standalone LLM and conventional RAG approaches?”</b>",
        body_style
    ))
    story.append(Paragraph("The results provide a partial affirmative answer, with different levels of evidence for each dimension.", body_style))
    story.append(Paragraph("Table X.13 — Research Question Evaluation", table_caption_style))
    t13_data = [
        [Paragraph("Dimension", th_style), Paragraph("Result", th_style), Paragraph("Interpretation", th_style)],
        [Paragraph("Accuracy", td_bold_style), Paragraph("Partially supported", td_style), Paragraph("D exceeded C but matched B", td_style)],
        [Paragraph("Traceability", td_bold_style), Paragraph("Supported with qualification", td_style), Paragraph("D provides structured provenance and verification traces", td_style)],
        [Paragraph("Reliability / safety", td_bold_style), Paragraph("Supported within benchmark", td_style), Paragraph("D produced no false certainty, false PASS, or false FAIL", td_style)],
        [Paragraph("Evidence grounding", td_bold_style), Paragraph("Supported architecturally", td_style), Paragraph("M7 prevents unsupported evidence values from entering deterministic verification", td_style)],
        [Paragraph("Missing-data handling", td_bold_style), Paragraph("Supported", td_style), Paragraph("D correctly identified all four ID cases", td_style)],
        [Paragraph("Deterministic verification", td_bold_style), Paragraph("Supported", td_style), Paragraph("M3 reproducibly evaluates supplied expressions", td_style)],
        [Paragraph("Generalisation", td_bold_style), Paragraph("Not established", td_style), Paragraph("Only OIML R 76-1:2006 and 12 cases were evaluated", td_style)],
    ]
    t13 = Table(t13_data, colWidths=[120, 140, 227])
    t13.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t13)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The accuracy result is particularly important. System D achieved the same raw accuracy as the standalone LLM: 66.7% = 66.7% while exceeding conventional RAG: 66.7% &gt; 58.3%. Therefore, the experiment does not support the hypothesis that the agentic architecture by itself increases raw decision accuracy over an unconstrained standalone LLM.",
        body_style
    ))
    story.append(Paragraph(
        "However, the reliability-oriented results show a different pattern. System B generated definitive decisions for two of four insufficient-data cases, whereas System D correctly abstained in all four.",
        body_style
    ))
    story.append(Paragraph(
        "Consequently, the evidence suggests that the principal benefit of the proposed architecture lies not simply in generating more correct answers, but in controlling the conditions under which an LLM-generated interpretation is permitted to become a compliance decision.",
        body_style
    ))
    
    # X.18 Discussion of the Central Architectural Finding
    story.append(Paragraph("X.18 Discussion of the Central Architectural Finding", h1_style))
    story.append(Paragraph(
        "The most important finding of the experiment is the distinction between reasoning capability and decision-control capability.",
        body_style
    ))
    story.append(Paragraph(
        "The LLM remains responsible for interpreting normative regulatory language. This is inherently difficult because OIML requirements can involve conditional applicability, parameter dependencies, qualitative obligations, evidence requirements, and mathematical criteria.",
        body_style
    ))
    story.append(Paragraph(
        "The deterministic layers operate downstream of that interpretation. They can establish: <i>Is the expression well formed? Are the required parameters available? Is the evidence supported and non-conflicting? What does the supplied expression evaluate to?</i> But they cannot independently establish: <i>Did the LLM formulate the complete and correct regulatory interpretation?</i>",
        body_style
    ))
    story.append(Paragraph(
        "The experiment’s COMP-005 result makes this distinction explicit. The numerical information was sufficient: L_required = 10, L_applied = 8. Yet the system still returned INSUFFICIENT_DATA because the LLM interpreted the condition incorrectly.",
        body_style
    ))
    story.append(Paragraph(
        "This indicates that the proposed architecture establishes a controlled decision boundary around probabilistic reasoning, rather than eliminating the need for probabilistic reasoning. That distinction is central to the interpretation of the results.",
        body_style
    ))
    
    # X.19 Limitations
    story.append(Paragraph("X.19 Limitations", h1_style))
    story.append(Paragraph("Several limitations constrain the conclusions that can be drawn from the experiment.", body_style))
    story.append(Paragraph("<b>X.19.1 Benchmark Size:</b> The benchmark contains only 12 cases. It was designed for controlled forensic evaluation of specific compliance-reasoning behaviours rather than statistical estimation across a large population. The results should therefore not be interpreted as statistically significant evidence of general superiority.", body_style))
    story.append(Paragraph("<b>X.19.2 Regulatory Scope:</b> The evaluation is limited to OIML R 76-1:2006 and specifically to the compliance conditions represented in the benchmark. The results do not establish performance on other OIML recommendations or unrelated regulatory standards.", body_style))
    story.append(Paragraph("<b>X.19.3 Rule-Based Baseline Scope:</b> System A is a deliberately constructed expert reference baseline containing deterministic rules for the benchmark’s target regulatory groups. Its 100% performance demonstrates that the selected benchmark can be solved deterministically when the relevant rules have already been formalized. It does not establish that equivalent performance can be achieved economically by manually encoding the entire standard.", body_style))
    story.append(Paragraph("<b>X.19.4 LLM Dependence:</b> The experiment evaluates a single LLM configuration, gemini-3.5-flash-lite. The results therefore do not establish that the same behaviour would occur with different language models.", body_style))
    story.append(Paragraph("<b>X.19.5 Temperature Configuration:</b> A temperature of 0.0 represents a greedy decoding configuration, but it does not make the complete system mathematically deterministic. Model-serving behaviour, API infrastructure, prompt serialization, and other implementation factors may still influence execution.", body_style))
    story.append(Paragraph("<b>X.19.6 Metric Asymmetry:</b> The traceability and hallucination diagnostics are not perfectly homogeneous across systems. They measure architecture-specific properties and should therefore be interpreted cautiously when making numerical cross-system comparisons.", body_style))
    story.append(Paragraph("<b>X.19.7 No Component-Level Ablation:</b> The final experiment compares complete systems. It does not independently isolate the causal contribution of M4, M5.7, M6, M7, or M3. Therefore, the results cannot establish that any individual component alone caused a particular performance difference.", body_style))
    story.append(Paragraph("<b>X.19.8 Conservative Abstention:</b> System D’s safety behaviour comes with a measurable cost. Four cases that had sufficient information for the benchmark’s ground-truth decision were nevertheless classified as INSUFFICIENT_DATA. Improving this behaviour without weakening evidence and validation safeguards remains an open research problem.", body_style))
    story.append(Paragraph("<b>X.19.9 Computational Overhead:</b> System D required substantially more LLM calls and approximately 8.7 times the latency of the standalone LLM/conventional RAG baselines. This overhead may be acceptable in high-assurance compliance workflows, but the trade-off should be considered in practical deployment.", body_style))
    
    # X.20 Overall Findings
    story.append(Paragraph("X.20 Overall Findings", h1_style))
    story.append(Paragraph("The M8 experiment produces five principal findings.", body_style))
    story.append(Paragraph("<b>Finding 1 — Agentic RAG did not increase raw accuracy over standalone LLM reasoning:</b> System D and System B both achieved 66.7% accuracy. Therefore, the proposed architecture should not be described as universally or inherently more accurate than standalone LLM reasoning.", body_style))
    story.append(Paragraph("<b>Finding 2 — Agentic RAG outperformed conventional single-shot RAG:</b> System D achieved 66.7% compared with 58.3% for System C. This provides evidence that iterative reasoning and controlled information acquisition can improve performance over a single retrieval-and-generation cycle within the evaluated benchmark.", body_style))
    story.append(Paragraph("<b>Finding 3 — The proposed architecture changed the failure mode:</b> System B generated false certainty in two insufficient-data cases, while all four System D errors were INSUFFICIENT_DATA. Thus, the principal distinction is not simply the number of incorrect decisions, but the nature of incorrect decisions.", body_style))
    story.append(Paragraph("<b>Finding 4 — Deterministic verification provides a useful boundary around LLM reasoning:</b> M5.7, M7, and M3 provide deterministic checks for structure, evidence, and expression evaluation. These mechanisms prevent unsupported information from directly becoming a final compliance decision within the evaluated architecture. They do not, however, guarantee that the LLM’s original regulatory interpretation is complete or correct.", body_style))
    story.append(Paragraph("<b>Finding 5 — Reliability improvements introduce computational cost:</b> The proposed architecture requires additional LLM calls, retrieval operations, validation, and evidence verification. The measured increase from approximately 1.20 seconds to 10.49 seconds per case demonstrates a clear trade-off between computational cost and decision-control mechanisms.", body_style))
    
    # X.21 Final Discussion
    story.append(Paragraph("X.21 Final Discussion", h1_style))
    story.append(Paragraph(
        "The experimental findings suggest that the value of Agentic RAG for regulatory compliance reasoning should not be evaluated exclusively through conventional classification accuracy.",
        body_style
    ))
    story.append(Paragraph(
        "A regulatory compliance system operates under a different requirement from a general question-answering system. In many circumstances, knowing that a decision cannot yet be established is itself a useful outcome.",
        body_style
    ))
    story.append(Paragraph(
        "The proposed framework explicitly models this through the INSUFFICIENT_DATA state and through deterministic gates between probabilistic reasoning and final evaluation.",
        body_style
    ))
    story.append(Paragraph(
        "The experiment demonstrates this behaviour clearly. Although System D did not achieve greater raw accuracy than the standalone LLM, it avoided the two false-certainty failures observed in the standalone system. Furthermore, it avoided the false FAIL observed in conventional RAG.",
        body_style
    ))
    story.append(Paragraph(
        "At the same time, the four conservative abstentions demonstrate that stronger safeguards introduce another problem: over-abstention. In particular, COMP-005 shows that the system can possess enough information to establish non-compliance while nevertheless requesting additional evidence because the LLM has incorrectly interpreted an already-failing criterion as an unresolved information requirement.",
        body_style
    ))
    story.append(Paragraph(
        "This observation provides an important direction for future work. The objective should not simply be to reduce abstentions. Rather, future improvements should distinguish between: <b>Missing evidence</b> and <b>Evidence demonstrating failure</b> without weakening the deterministic safety boundaries.",
        body_style
    ))
    story.append(Paragraph(
        "The resulting architecture can therefore be understood as a hybrid compliance-reasoning system in which probabilistic language understanding is used for semantic interpretation and information acquisition, while deterministic mechanisms provide constraints over evidence, computation, and final decision formation.",
        body_style
    ))
    story.append(Paragraph(
        "Within the limitations of the 12-case OIML R 76-1:2006 evaluation, the results support the conclusion that this architecture provides stronger traceability and more conservative evidence handling than the evaluated standalone LLM and conventional RAG configurations, while achieving accuracy comparable to the standalone LLM and higher accuracy than conventional single-shot RAG.",
        body_style
    ))
    story.append(Paragraph(
        "The findings do not establish universal superiority, statistical generalization, or guaranteed compliance correctness. Instead, they demonstrate a more specific and defensible contribution: an architecture for placing explicit evidence and verification boundaries around LLM-based regulatory reasoning.",
        body_style
    ))
    
    # X.22 Chapter Conclusion
    story.append(Paragraph("X.22 Chapter Conclusion", h1_style))
    story.append(Paragraph(
        "This chapter evaluated four approaches to OIML R 76-1:2006 compliance reasoning. The deterministic rule-based reference achieved 100% accuracy on the controlled benchmark, while the standalone LLM, conventional RAG, and proposed Agentic RAG achieved 66.7%, 58.3%, and 66.7%, respectively.",
        body_style
    ))
    story.append(Paragraph(
        "The proposed Agentic RAG framework therefore did not demonstrate superior raw accuracy over the standalone LLM. However, it exceeded conventional RAG in overall accuracy and demonstrated a substantially more conservative decision profile. In particular, System D produced zero false PASS, zero false FAIL, and zero false-certainty decisions within the evaluated benchmark. All four of its incorrect predictions resulted in INSUFFICIENT_DATA abstentions.",
        body_style
    ))
    story.append(Paragraph(
        "The results further demonstrate the complementary roles of retrieval, structured reasoning, deterministic validation, evidence verification, and symbolic evaluation. The deterministic components provide reproducible downstream verification and constrain unsupported evidence from directly reaching the final decision path, while the LLM remains responsible for regulatory interpretation and adaptive information acquisition.",
        body_style
    ))
    story.append(Paragraph(
        "The principal limitation is that deterministic verification cannot independently correct an incomplete or incorrect regulatory interpretation produced upstream by the LLM. This was demonstrated by COMP-005, where sufficient information existed to establish non-compliance but the LLM interpreted the condition as requiring additional evidence.",
        body_style
    ))
    story.append(Paragraph(
        "Overall, the experimental evidence partially supports the research question. The proposed Agentic RAG framework demonstrated improvements in evidence control, provenance structure, and conservative handling of insufficient information, while matching standalone LLM accuracy and exceeding conventional RAG accuracy. These improvements were achieved at the cost of increased computational latency and continued dependence on LLM-based regulatory interpretation.",
        body_style
    ))
    story.append(Paragraph(
        "The central contribution demonstrated by the experiment is therefore not that Agentic RAG makes regulatory reasoning universally more accurate, but that an evidence-grounded agentic architecture can place explicit verification and abstention boundaries around probabilistic regulatory reasoning, thereby changing the failure behaviour of the overall compliance system.",
        body_style
    ))
    
    # Build Document
    doc.build(story, canvasmaker=AcademicNumberedCanvas)
    print(f"Successfully compiled Chapter X PDF: {pdf_path.resolve()} ({pdf_path.stat().st_size} bytes)")
    return pdf_path


if __name__ == "__main__":
    output_pdf = sys.argv[1] if len(sys.argv) > 1 else "Chapter_X_Results_and_Discussion.pdf"
    create_chapter_x_pdf(output_pdf)
