"""
Generates a PDF comparison table of the 3 embedding models.
Run: python generate_comparison_pdf.py
Output: embedding_models_comparison.pdf
"""
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

OUTPUT_FILE = "embedding_models_comparison.pdf"

# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

ROWS = [
    # (Comparison Point, OpenAI text-embedding-3-small, granite-embedding-125m-english, BAAI/bge-m3)
    (
        "1. Provider & Origin",
        "OpenAI (USA). Proprietary cloud API model. Part of the third-generation embedding series released January 2024.",
        "IBM Research. Open-source model from the Granite family — the same model family as Granite Guardian used in this project.",
        "Beijing Academy of AI (BAAI). Fully open-source. Released as a research model with state-of-the-art benchmark results.",
    ),
    (
        "2. Deployment Mode",
        "Cloud API only. Text is sent to OpenAI servers over HTTPS. No local installation of the model itself — only the openai Python client is needed.",
        "Runs entirely locally via the sentence-transformers library. No internet connection required after the one-time model download.",
        "Runs entirely locally via sentence-transformers. No internet connection required after the one-time model download (~2 GB).",
    ),
    (
        "3. Vector Dimensions",
        "1536 dimensions. Supports dimension reduction (Matryoshka) — you can truncate to 512 or 256 dimensions with minimal quality loss to save storage.",
        "768 dimensions. Fixed output size. Smaller vectors mean faster KNN search and lower storage cost in pgvector.",
        "1024 dimensions. Fixed output size. Larger than Granite, smaller than OpenAI. Balances quality and storage cost.",
    ),
    (
        "4. Max Input Token Length",
        "8,191 tokens per input. Long documents can be embedded with fewer chunks, preserving more context per vector.",
        "512 tokens per input. The shortest context window of the three. Chunks longer than 512 tokens are truncated — requires careful chunking strategy.",
        "8,192 tokens per input. Matches OpenAI's context length. Long documents, legal text, and research papers can be embedded with minimal chunking.",
    ),
    (
        "5. Cost",
        "$0.02 per 1 million tokens. 5x cheaper than the previous ada-002 model. Costs compound at scale — 100M tokens/month = $2,000/month.",
        "Free. Runs on your own hardware. Only cost is compute time (electricity / cloud VM). No per-token billing ever.",
        "Free. Runs on your own hardware. No per-token billing. Slightly higher compute cost than Granite due to larger model size.",
    ),
    (
        "6. Language Support",
        "Strong multilingual support. MIRACL multilingual benchmark score improved from 31.4% (ada-002) to 44.0%. Good for mixed-language corpora.",
        "English only. Not suitable for multilingual content. Optimised specifically for English enterprise text.",
        "100+ languages supported natively. Achieves state-of-the-art results on multilingual and cross-lingual retrieval benchmarks. Best choice for multilingual data.",
    ),
    (
        "7. Retrieval Quality (MTEB)",
        "62.3% average on MTEB English benchmark. High quality, especially for semantic search and RAG applications.",
        "Competitive on English retrieval tasks for its size class. Optimised for enterprise retrieval — not the highest raw MTEB score but strong for its parameter count.",
        "State-of-the-art on multilingual, cross-lingual, and long-document retrieval benchmarks. Supports dense, sparse, and multi-vector (ColBERT) retrieval modes in one model.",
    ),
    (
        "8. Inference Speed (CPU)",
        "Not applicable — inference runs on OpenAI's GPU infrastructure. API latency is typically 100–300ms per batch depending on network.",
        "Fast on CPU. 125M parameters is lightweight. Suitable for real-time inference and large batch CronJobs without a GPU.",
        "Slower on CPU than Granite due to larger model size. Suitable for batch CronJobs. For real-time inference a GPU is recommended.",
    ),
    (
        "9. Privacy & Compliance",
        "Data leaves your environment and is processed on OpenAI's servers. Subject to OpenAI's data usage policy. Not suitable for sensitive or regulated data without a data processing agreement.",
        "Data never leaves your infrastructure. IBM trained the model exclusively on enterprise-appropriate data with full governance oversight. Strong compliance posture.",
        "Data never leaves your infrastructure. Fully open-source — you can inspect the training process and weights. No vendor lock-in. Good compliance posture for regulated environments.",
    ),
    (
        "10. Best Fit for This Project",
        "Best choice if retrieval quality is the top priority and data sensitivity is not a concern. Simplest to integrate — no local GPU or model management needed. Introduces external API dependency.",
        "Best choice for ecosystem alignment (pairs naturally with Granite Guardian), fast CPU inference, and IBM governance guarantees. Ideal if chunks stay under 512 tokens.",
        "Best choice for maximum retrieval quality with no external dependency. Handles long documents natively. Recommended if the benchmark shows superior recall@5 on domain data.",
    ),
]

# ---------------------------------------------------------------------------
# Use cases content — per model, 10 scenarios each
# ---------------------------------------------------------------------------

USE_CASES = {
    "OpenAI\ntext-embedding-3-small": [
        ("1. Rapid Prototyping",
         "Ideal when you need a working semantic search or RAG pipeline in hours, not days. No model management, no GPU setup — just an API key and you are embedding."),
        ("2. SaaS Products",
         "Best fit for commercial SaaS applications where the team does not want to manage ML infrastructure. Offload embedding compute entirely to OpenAI."),
        ("3. Mixed-Language Content",
         "Strong multilingual performance (MIRACL 44%) makes it suitable for products serving users in multiple languages from a single model."),
        ("4. Semantic Search over Public Data",
         "When the documents being embedded are not sensitive or regulated, the cloud API is the simplest path to high-quality semantic search."),
        ("5. Small-to-Medium Corpora",
         "Cost is predictable and low for corpora under ~50M tokens/month. Above that, local models become more economical."),
        ("6. RAG Applications (General Domain)",
         "Works well as the retrieval backbone for general-purpose RAG chatbots where domain specificity is not critical."),
        ("7. Startups & Hackathons",
         "Zero infrastructure overhead makes it the fastest way to ship an embedding-powered feature. No DevOps required."),
        ("8. Dimension-Flexible Storage",
         "Matryoshka support lets you store 256-dim vectors instead of 1536 to cut pgvector storage costs, with only a small quality trade-off."),
        ("9. Benchmarking Baseline",
         "Commonly used as the quality baseline when evaluating local models. If a local model matches its recall@5, you can switch and save cost."),
        ("10. Teams Without ML Expertise",
         "No model selection, no fine-tuning, no hardware decisions. The right choice when the team's strength is product, not ML infrastructure."),
    ],
    "IBM\ngranite-embedding-125m-english": [
        ("1. Regulated & Compliance-Sensitive Data",
         "Data never leaves your infrastructure. IBM trained the model on enterprise-appropriate data with governance oversight — the right choice for healthcare, finance, and legal content."),
        ("2. IBM / Granite Ecosystem Projects",
         "Natural fit when Granite Guardian is already in the stack. Consistent model family, consistent governance, single vendor relationship."),
        ("3. Air-Gapped Environments",
         "Runs fully offline after the one-time download. Suitable for secure government, defence, or on-premise enterprise deployments with no internet access."),
        ("4. Real-Time Inference on CPU",
         "At 125M parameters it is fast enough for synchronous embedding at request time on standard CPU hardware — no GPU required."),
        ("5. High-Frequency Batch Jobs",
         "Lightweight model means a CronJob can process large document volumes quickly without expensive GPU instances."),
        ("6. Short-Document Corpora",
         "The 512-token limit is not a constraint when documents are naturally short — support tickets, emails, product descriptions, news headlines."),
        ("7. Cost-Sensitive Production Workloads",
         "Zero per-token cost. For workloads processing hundreds of millions of tokens per month, the savings over API models are substantial."),
        ("8. English Enterprise Knowledge Bases",
         "Optimised for English enterprise text — internal wikis, policy documents, SOPs, technical manuals. Strong retrieval quality in this domain."),
        ("9. Edge Deployment",
         "Small enough to run on edge devices or low-resource VMs. Suitable for embedded systems or IoT scenarios requiring local semantic search."),
        ("10. Teams Wanting Vendor Accountability",
         "IBM provides enterprise support, model cards, and governance documentation. Suitable for organisations that need a named vendor behind their AI components."),
    ],
    "BAAI\nbge-m3": [
        ("1. Long-Document Retrieval",
         "8,192-token context window means legal contracts, research papers, and technical manuals can be embedded with minimal chunking, preserving full document context."),
        ("2. Multilingual & Cross-Lingual Search",
         "100+ language support with state-of-the-art cross-lingual benchmark results. The best local option for corpora mixing English, French, Arabic, Chinese, and others."),
        ("3. High-Precision RAG Pipelines",
         "Multi-vector (ColBERT) retrieval mode provides the highest precision retrieval at the cost of more storage and compute — ideal when answer quality is critical."),
        ("4. Research & Academic Applications",
         "Handles long academic papers, citations, and technical content natively. Strong performance on long-document benchmarks makes it the preferred choice for research tools."),
        ("5. Hybrid Retrieval Systems",
         "Uniquely supports dense, sparse (BM25-style), and multi-vector retrieval in one model. You can switch retrieval strategy without changing the embedding model."),
        ("6. Privacy-First, High-Quality Retrieval",
         "When you need both data privacy (fully local) and the best possible retrieval quality, BGE-M3 is the strongest available option without a cloud dependency."),
        ("7. Legal & Contract Analysis",
         "Long context + high retrieval quality makes it well-suited for semantic search over legal documents, contracts, and regulatory filings."),
        ("8. Internal Knowledge Management",
         "Large enterprise knowledge bases with long-form content (design docs, architecture decisions, runbooks) benefit from the long context window and high recall."),
        ("9. GPU-Accelerated Production Systems",
         "When a GPU is available, BGE-M3 inference is fast enough for real-time retrieval at scale. The quality-to-cost ratio is excellent in GPU environments."),
        ("10. Benchmarking & Model Selection",
         "Frequently used as the open-source quality ceiling when evaluating embedding models. If another model matches BGE-M3 recall@5 on your data, it is likely sufficient."),
    ],
}

# ---------------------------------------------------------------------------
# PDF generation
# ---------------------------------------------------------------------------

def build_pdf():
    doc = SimpleDocTemplate(
        OUTPUT_FILE,
        pagesize=landscape(A4),
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        fontSize=16,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=6,
        alignment=TA_CENTER,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#555555"),
        spaceAfter=16,
        alignment=TA_CENTER,
    )
    header_style = ParagraphStyle(
        "Header",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.white,
        fontName="Helvetica-Bold",
        alignment=TA_CENTER,
        leading=13,
    )
    point_style = ParagraphStyle(
        "Point",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#1a1a2e"),
        fontName="Helvetica-Bold",
        leading=11,
        alignment=TA_LEFT,
    )
    cell_style = ParagraphStyle(
        "Cell",
        parent=styles["Normal"],
        fontSize=7.5,
        textColor=colors.HexColor("#2d2d2d"),
        leading=11,
        alignment=TA_LEFT,
    )

    # Column widths
    page_width = landscape(A4)[0] - 3 * cm
    col_widths = [page_width * 0.14, page_width * 0.286, page_width * 0.286, page_width * 0.286]

    # Build table data
    header_row = [
        Paragraph("Comparison Point", header_style),
        Paragraph("OpenAI\ntext-embedding-3-small", header_style),
        Paragraph("IBM\ngranite-embedding-125m-english", header_style),
        Paragraph("BAAI\nbge-m3", header_style),
    ]

    table_data = [header_row]
    for i, (point, col1, col2, col3) in enumerate(ROWS):
        table_data.append([
            Paragraph(point, point_style),
            Paragraph(col1, cell_style),
            Paragraph(col2, cell_style),
            Paragraph(col3, cell_style),
        ])

    # Alternating row colours
    HEADER_BG   = colors.HexColor("#1a1a2e")
    ROW_LIGHT   = colors.HexColor("#f4f6fb")
    ROW_DARK    = colors.HexColor("#e8ecf5")
    POINT_BG    = colors.HexColor("#dce3f0")
    GRID_COLOR  = colors.HexColor("#b0b8d0")

    style_cmds = [
        # Header
        ("BACKGROUND",   (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0), 9),
        ("ALIGN",        (0, 0), (-1, 0), "CENTER"),
        ("VALIGN",       (0, 0), (-1, 0), "MIDDLE"),
        ("ROWBACKGROUND",(0, 0), (-1, 0), HEADER_BG),
        # Grid
        ("GRID",         (0, 0), (-1, -1), 0.4, GRID_COLOR),
        ("BOX",          (0, 0), (-1, -1), 1.0, colors.HexColor("#1a1a2e")),
        # Padding
        ("TOPPADDING",   (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
        ("LEFTPADDING",  (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        # Vertical alignment
        ("VALIGN",       (0, 1), (-1, -1), "TOP"),
        # Point column background
        ("BACKGROUND",   (0, 1), (0, -1), POINT_BG),
    ]

    # Alternating row backgrounds for data columns
    for row_idx in range(1, len(table_data)):
        bg = ROW_LIGHT if row_idx % 2 == 1 else ROW_DARK
        style_cmds.append(("BACKGROUND", (1, row_idx), (-1, row_idx), bg))

    table = Table(table_data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle(style_cmds))

    footer_style = ParagraphStyle(
        "Footer", parent=styles["Normal"], fontSize=6.5,
        textColor=colors.grey, alignment=TA_CENTER,
    )
    section_title_style = ParagraphStyle(
        "SectionTitle", parent=styles["Normal"], fontSize=13,
        textColor=colors.HexColor("#1a1a2e"), fontName="Helvetica-Bold",
        spaceAfter=8, spaceBefore=4, alignment=TA_CENTER,
    )
    model_header_style = ParagraphStyle(
        "ModelHeader", parent=styles["Normal"], fontSize=9,
        textColor=colors.white, fontName="Helvetica-Bold",
        alignment=TA_CENTER, leading=13,
    )
    uc_num_style = ParagraphStyle(
        "UCNum", parent=styles["Normal"], fontSize=8,
        textColor=colors.HexColor("#1a1a2e"), fontName="Helvetica-Bold", leading=11,
    )
    uc_cell_style = ParagraphStyle(
        "UCCell", parent=styles["Normal"], fontSize=7.5,
        textColor=colors.HexColor("#2d2d2d"), leading=11,
    )

    MODEL_COLORS = {
        "OpenAI\ntext-embedding-3-small":     colors.HexColor("#10a37f"),
        "IBM\ngranite-embedding-125m-english": colors.HexColor("#0f62fe"),
        "BAAI\nbge-m3":                        colors.HexColor("#c0392b"),
    }
    MODEL_LIGHT = {
        "OpenAI\ntext-embedding-3-small":     colors.HexColor("#e8f8f4"),
        "IBM\ngranite-embedding-125m-english": colors.HexColor("#e8f0fe"),
        "BAAI\nbge-m3":                        colors.HexColor("#fdf0ef"),
    }
    MODEL_DARK = {
        "OpenAI\ntext-embedding-3-small":     colors.HexColor("#d0f0e8"),
        "IBM\ngranite-embedding-125m-english": colors.HexColor("#d0e4fc"),
        "BAAI\nbge-m3":                        colors.HexColor("#faddda"),
    }

    # Full page width for use-case tables (one model per page)
    uc_page_w = landscape(A4)[0] - 3 * cm
    col_label = uc_page_w * 0.22
    col_desc  = uc_page_w * 0.78

    story = [
        # Page 1 — technical comparison
        Paragraph("Embedding Model Comparison", title_style),
        Paragraph(
            "Agentic AI Cluster — Phase 1 · ML/AI Team · 10-Point Technical Comparison",
            subtitle_style,
        ),
        table,
        Spacer(1, 0.4 * cm),
        Paragraph(
            "Sources: OpenAI blog (Jan 2024), HuggingFace model cards (ibm-granite, BAAI/bge-m3), "
            "MTEB leaderboard, Phase 1 project brief. "
            "Content rephrased for compliance with licensing restrictions.",
            footer_style,
        ),
    ]

    # One page per model for use cases
    for model_name, cases in USE_CASES.items():
        hdr_bg = MODEL_COLORS[model_name]
        light  = MODEL_LIGHT[model_name]
        dark   = MODEL_DARK[model_name]

        uc_data = [[
            Paragraph("Use Case", model_header_style),
            Paragraph("When to Use — " + model_name.replace("\n", " "), model_header_style),
        ]]
        for num_label, description in cases:
            uc_data.append([
                Paragraph(num_label, uc_num_style),
                Paragraph(description, uc_cell_style),
            ])

        uc_style_cmds = [
            ("BACKGROUND",    (0, 0), (-1, 0), hdr_bg),
            ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN",         (0, 0), (-1, 0), "CENTER"),
            ("VALIGN",        (0, 0), (-1, 0), "MIDDLE"),
            ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b8d0")),
            ("BOX",           (0, 0), (-1, -1), 1.2, hdr_bg),
            ("TOPPADDING",    (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
            ("VALIGN",        (0, 1), (-1, -1), "TOP"),
            ("BACKGROUND",    (0, 1), (0, -1), colors.HexColor("#efefef")),
        ]
        for row_idx in range(1, len(uc_data)):
            bg = light if row_idx % 2 == 1 else dark
            uc_style_cmds.append(("BACKGROUND", (1, row_idx), (1, row_idx), bg))

        t = Table(uc_data, colWidths=[col_label, col_desc], repeatRows=1)
        t.setStyle(TableStyle(uc_style_cmds))

        story += [
            PageBreak(),
            Paragraph("Use Cases — " + model_name.replace("\n", " "), section_title_style),
            Paragraph(
                "Agentic AI Cluster — Phase 1 · ML/AI Team · When to use this model",
                subtitle_style,
            ),
            t,
            Spacer(1, 0.4 * cm),
            Paragraph(
                "Use case descriptions are based on model specifications and Phase 1 project requirements.",
                footer_style,
            ),
        ]

    doc.build(story)
    print(f"PDF saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_pdf()
