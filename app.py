"""
Proposal Template Cloning & Smart Rewriting System v4 — FastAPI
================================================================
Uses pymupdf4llm for deep PDF extraction with layout preservation.
Upload PDF → Extract page-wise markdown → Store as JSON template → LLM rewrites → Generate PDF
"""

import os
import json
import re
import logging
import datetime
import traceback
import shutil
from pathlib import Path

import pymupdf4llm
import pdfplumber
import openai
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

# =====================================================
# LOGGING SETUP
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("proposal")
logger.setLevel(logging.DEBUG)

# =====================================================
# APP SETUP
# =====================================================

app = FastAPI(title="ProposalForge", version="4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
TEMPLATE_DIR = BASE_DIR / "templates_json"
STATIC_DIR = BASE_DIR / "static"

for d in [UPLOAD_DIR, OUTPUT_DIR, TEMPLATE_DIR]:
    d.mkdir(exist_ok=True)

# Serve static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# OpenAI
openai.api_key = os.environ.get("OPENAI_API_KEY", "")


# =====================================================
# STEP 1: DEEP PDF EXTRACTION using pymupdf4llm
# =====================================================

def extract_pdf_deep(pdf_path: str) -> dict:
    logger.info(f"[EXTRACT] Starting extraction: {pdf_path}")

    # Phase 1: pymupdf4llm — page-wise markdown with headings, lists, tables
    logger.info("[EXTRACT] Phase 1: pymupdf4llm markdown extraction...")
    pages_md = pymupdf4llm.to_markdown(
        pdf_path, page_chunks=True, write_images=False,
    )
    logger.info(f"[EXTRACT] Phase 1 done: {len(pages_md)} pages extracted")

    # Phase 2: pdfplumber — structured table extraction
    logger.info("[EXTRACT] Phase 2: pdfplumber table extraction...")
    tables_by_page = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_tables = page.extract_tables()
            cleaned_tables = []
            for table in (page_tables or []):
                if table and len(table) > 1:
                    cleaned = []
                    for row in table:
                        if row:
                            cleaned.append([(cell.strip() if cell else "") for cell in row])
                    if cleaned:
                        cleaned = [r for r in cleaned if any(c for c in r)]
                        if len(cleaned) > 1:
                            cleaned_tables.append({
                                "headers": cleaned[0],
                                "rows": cleaned[1:],
                                "num_rows": len(cleaned) - 1,
                                "num_cols": len(cleaned[0])
                            })
            if cleaned_tables:
                tables_by_page[i + 1] = cleaned_tables
    logger.info(f"[EXTRACT] Phase 2 done: tables found on pages {list(tables_by_page.keys())}")

    # Phase 3: Parse markdown into structured sections
    logger.info("[EXTRACT] Phase 3: Parsing markdown into sections...")
    all_sections = []
    page_contents = []

    noise_re = re.compile(r'^\d*\s*Proprietary\s*&?\s*Confidential.*$', re.IGNORECASE)
    toc_dots_re = re.compile(r'\.{4,}')
    is_toc = False

    for page_idx, page_data in enumerate(pages_md):
        page_num = page_idx + 1
        raw_md = page_data.get("text", "")

        clean_lines = []
        for line in raw_md.split("\n"):
            stripped = line.strip()
            if noise_re.match(stripped):
                continue
            if stripped.lower().startswith("table of contents") or stripped == "## Table of Contents":
                is_toc = True
                continue
            if is_toc and (toc_dots_re.search(stripped) or not stripped):
                continue
            if is_toc and stripped.startswith("## ") and not toc_dots_re.search(stripped):
                is_toc = False
            elif is_toc:
                continue
            clean_lines.append(line)

        clean_md = "\n".join(clean_lines).strip()
        page_contents.append({"page": page_num, "markdown": clean_md})

    # Phase 4: Split into sections by ## headings
    full_md = "\n\n".join(p["markdown"] for p in page_contents)
    section_splits = re.split(r'\n(?=## )', full_md)

    for chunk in section_splits:
        chunk = chunk.strip()
        if not chunk:
            continue

        heading_match = re.match(r'^##\s*#?\s*(.+?)(?:\n|$)', chunk)
        if heading_match:
            title = heading_match.group(1).strip()
            title = re.sub(r'\*\*(.+?)\*\*', r'\1', title)
            body = chunk[heading_match.end():].strip()
        else:
            title = ""
            body = chunk

        if not title and not body:
            continue
        if title and len(title) < 2:
            continue
        if title and re.match(r'^[a-zA-Z]\.', title):
            continue
        if title and re.match(r'^\d+\.\d+\.\s', title):
            continue
        if title and title.isupper() and len(title.split()) < 6:
            continue
        if title and 'proprietary' in title.lower():
            continue

        num_match = re.match(r'^(\d+(?:\.\d+)?)\s+([A-Z][\w\s&\-–—,()\'\"]+)$', title)
        section_number = ""
        section_title_clean = title
        if num_match:
            section_number = num_match.group(1)
            section_title_clean = num_match.group(2).strip()

        if title and re.match(r'^\d+\.\s+\w', title) and not num_match:
            if all_sections:
                all_sections[-1]["body_markdown"] += f"\n{title}\n{body}"
                all_sections[-1]["body_elements"].extend(_parse_body_elements(f"{title}\n{body}"))
                all_sections[-1]["word_count"] = len(all_sections[-1]["body_markdown"].split())
            continue

        page_num = _find_page(title, page_contents)
        section_tables = []
        if page_num in tables_by_page:
            section_tables.extend(tables_by_page[page_num])
        if (page_num + 1) in tables_by_page:
            section_tables.extend(tables_by_page[page_num + 1])

        body_elements = _parse_body_elements(body)

        all_sections.append({
            "title": title,
            "title_clean": section_title_clean,
            "section_number": section_number,
            "is_subsection": "." in section_number if section_number else False,
            "page": page_num,
            "body_markdown": body,
            "body_elements": body_elements,
            "tables": section_tables,
            "has_table": len(section_tables) > 0 or '|' in body,
            "word_count": len(body.split()),
        })

    # Post-processing
    cover_titles = {"Web App Development Proposal", "TPoint Tech Pvt. Ltd.", "COPYRIGHT NOTICE"}
    all_sections = [s for s in all_sections
                    if not (s["page"] == 1 and (
                        s["title"] in cover_titles or
                        (not s["section_number"] and s["word_count"] < 10)
                    ))]

    merged_sections = []
    for sec in all_sections:
        if not sec["section_number"] and merged_sections and sec["title"] not in cover_titles:
            prev = merged_sections[-1]
            extra = f"\n\n**{sec['title']}**\n{sec['body_markdown']}" if sec['title'] else f"\n{sec['body_markdown']}"
            prev["body_markdown"] += extra
            prev["body_elements"].extend(sec["body_elements"])
            prev["word_count"] = len(prev["body_markdown"].split())
            if sec["tables"]:
                prev["tables"].extend(sec["tables"])
                prev["has_table"] = True
        else:
            merged_sections.append(sec)
    all_sections = merged_sections

    seen_titles = {}
    unique_sections = []
    for sec in all_sections:
        key = sec["title"].lower().strip()
        if key in seen_titles:
            existing = seen_titles[key]
            if sec["word_count"] > existing["word_count"]:
                idx = unique_sections.index(existing)
                unique_sections[idx] = sec
                seen_titles[key] = sec
            elif sec["body_markdown"] and sec["body_markdown"] not in existing["body_markdown"]:
                existing["body_markdown"] += "\n" + sec["body_markdown"]
                existing["body_elements"].extend(sec["body_elements"])
                existing["word_count"] = len(existing["body_markdown"].split())
        else:
            seen_titles[key] = sec
            unique_sections.append(sec)

    logger.info(f"[EXTRACT] Phase 3-4 done: {len(unique_sections)} sections detected")
    for i, sec in enumerate(unique_sections):
        logger.debug(f"  Section {i+1}: {sec['title']} ({sec['word_count']}w, tables:{len(sec.get('tables',[]))})")

    return {
        "metadata": {
            "filename": os.path.basename(pdf_path),
            "total_pages": len(pages_md),
            "total_sections": len(unique_sections),
            "extracted_at": datetime.datetime.now().isoformat(),
            "extraction_method": "pymupdf4llm + pdfplumber"
        },
        "pages": page_contents,
        "sections": unique_sections,
        "tables_by_page": {str(k): v for k, v in tables_by_page.items()}
    }


def _find_page(text: str, page_contents: list) -> int:
    for p in page_contents:
        if text and text in p["markdown"]:
            return p["page"]
    return 1


def _parse_body_elements(body: str) -> list:
    elements = []
    for line in body.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("|") and "|" in stripped[1:]:
            elements.append({"type": "table_row", "content": stripped})
        elif re.match(r'^\|[-|:\s]+\|$', stripped):
            elements.append({"type": "table_separator", "content": stripped})
        elif re.match(r'^\d+\.\s', stripped):
            elements.append({"type": "numbered_item", "content": stripped})
        elif re.match(r'^\d+\.\d+\.?\s', stripped):
            elements.append({"type": "sub_numbered_item", "content": stripped})
        elif re.match(r'^[a-z]\.\s', stripped):
            elements.append({"type": "lettered_item", "content": stripped})
        elif stripped.startswith("- ") or stripped.startswith("• "):
            elements.append({"type": "bullet", "content": stripped})
        elif line.startswith("   - ") or line.startswith("   • "):
            elements.append({"type": "sub_bullet", "content": stripped})
        elif stripped.startswith("**") and stripped.endswith("**"):
            elements.append({"type": "bold_heading", "content": stripped.strip("* ")})
        else:
            elements.append({"type": "paragraph", "content": stripped})
    return elements


# =====================================================
# STEP 2: BUILD TEMPLATE JSON
# =====================================================

def build_template_json(structure: dict, user_metadata: dict) -> dict:
    sections_clean = []
    for i, sec in enumerate(structure["sections"]):
        sections_clean.append({
            "index": i,
            "title": sec["title"],
            "title_clean": sec["title_clean"],
            "section_number": sec["section_number"],
            "is_subsection": sec["is_subsection"],
            "section_type": _classify_section(sec["title"]),
            "page": sec["page"],
            "body_markdown": sec["body_markdown"],
            "body_elements": sec["body_elements"],
            "tables": sec["tables"],
            "has_table": sec["has_table"],
            "word_count": sec["word_count"],
        })

    return {
        "template_id": f"tmpl_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "metadata": {
            **structure["metadata"],
            "domain": user_metadata.get("domain", ""),
            "industry": user_metadata.get("industry", ""),
            "use_case": user_metadata.get("use_case", ""),
            "client_size": user_metadata.get("client_size", ""),
            "region": user_metadata.get("region", ""),
            "complexity": user_metadata.get("complexity", "medium"),
            "tags": user_metadata.get("tags", []),
        },
        "structure": {
            "sections": sections_clean,
            "tables_by_page": structure.get("tables_by_page", {}),
        }
    }


def _classify_section(title: str) -> str:
    t = title.lower()
    for key, val in {
        "introduction": "introduction", "purpose": "purpose",
        "proposed scope": "scope_of_work", "scope of work": "scope_of_work", "scope": "scope_of_work",
        "assumptions": "assumptions", "out of scope": "out_of_scope",
        "technology stack": "technology", "monolithic": "technology", "separate frontend": "technology",
        "pricing": "pricing", "timeline": "pricing",
        "payment": "payment_terms", "terms & conditions": "terms_conditions", "other terms": "terms_conditions",
        "deliverables": "deliverables", "change management": "change_management",
        "primary contacts": "contacts", "proposal acceptance": "acceptance",
        "appendix": "appendix", "functional requirements": "appendix",
        "requirements": "appendix", "identified users": "appendix", "features for": "appendix",
    }.items():
        if key in t:
            return val
    return "general"


# =====================================================
# STEP 3: LLM REWRITE
# =====================================================

def generate_proposal(template_json: dict, user_input: dict) -> dict:
    sections = template_json["structure"]["sections"]
    logger.info(f"[LLM] Generating proposal with {len(sections)} sections...")

    template_repr = ""
    for sec in sections:
        template_repr += f"\n{'='*70}\n"
        template_repr += f"SECTION [{sec['index']}]: {sec['title']}\n"
        template_repr += f"Type: {sec['section_type']} | Words: {sec['word_count']} | "
        template_repr += f"Has Table: {sec['has_table']} | Sub: {sec['is_subsection']}\n"
        template_repr += f"--- FULL ORIGINAL CONTENT (MARKDOWN) ---\n"
        template_repr += sec['body_markdown']
        if sec['tables']:
            template_repr += f"\n--- STRUCTURED TABLES ---\n"
            for ti, tbl in enumerate(sec['tables']):
                template_repr += f"Table {ti+1}: {json.dumps(tbl, indent=2)}\n"
        template_repr += "\n"

    logger.debug(f"[LLM] Template representation: {len(template_repr)} chars")

    system_prompt = """You are an expert business proposal writer. Your job is to CLONE a proposal template
and rewrite it for a new client/project while maintaining IDENTICAL structure.

STRICT RULES — FOLLOW EXACTLY:

1. STRUCTURE: Output the EXACT SAME number of sections in the EXACT SAME order with EXACT SAME numbering.
2. FORMATTING: If the original section uses:
   - Numbered lists (1. 2. 3.) → your output MUST use numbered lists
   - Bullet points (- or •) → your output MUST use bullet points
   - Sub-items (a. b. or 1.1 1.2) → your output MUST use sub-items
   - Paragraphs → your output MUST use paragraphs of SIMILAR length
3. WORD COUNT: Each section must be within 15% of the original word count.
4. TABLES: If original has a table, output MUST include a table with:
   - SAME column headers (adapted for new context)
   - SAME number of rows (content changed)
   - Formatted as JSON: {"headers": [...], "rows": [[...], ...]}
5. NAMES: Replace ALL references to the old company/client with new ones.
6. CONTENT: Adapt technical details to match the new project but keep the same depth/detail level.
7. BOILERPLATE: For legal sections (Terms, Change Management, etc.) — keep the SAME legal language, only swap names/entities.
8. TONE: Match the exact professional tone of the original.

Return ONLY valid JSON with this structure (no markdown fences, no extra text):
{
  "proposal_title": "...",
  "sections": [
    {
      "index": 0,
      "title": "exact section title with number",
      "body": "Full section content with \\n for line breaks.\\n1. Numbered items like this\\n- Bullet items like this",
      "tables": [{"headers": [...], "rows": [[...], ...]}] or []
    }
  ]
}"""

    user_prompt = f"""Clone this proposal for a completely new client/project.

=== ORIGINAL PROPOSAL TEMPLATE — FOLLOW THIS STRUCTURE EXACTLY ===
{template_repr}

=== NEW PROPOSAL DETAILS ===
Client Name: {user_input.get('client_name', 'N/A')}
Our Company Name: {user_input.get('company_name', 'N/A')}
Project Title: {user_input.get('project_title', 'N/A')}
Project Description: {user_input.get('project_description', 'N/A')}
Industry: {user_input.get('industry', 'N/A')}
Timeline: {user_input.get('timeline', 'N/A')}
Budget: {user_input.get('budget', 'N/A')}
Special Requirements: {user_input.get('special_requirements', 'None')}

REMEMBER:
- The original company was "Jellyfish Technologies" / "JFT" → replace with "{user_input.get('company_name', 'Our Company')}"
- The original client was "TPoint Tech Pvt. Ltd." → replace with "{user_input.get('client_name', 'New Client')}"
- Generate ALL {len(sections)} sections. Do NOT skip any.
- Each section must match the original's formatting pattern (lists, bullets, paragraphs, tables).
- Word count per section must be within 15% of original."""

    try:
        logger.info("[LLM] Sending request to OpenAI...")
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=16000,
        )
        logger.info(f"[LLM] Response received. Tokens used: {response.get('usage', {})}")

        raw = response.choices[0].message.content
        logger.debug(f"[LLM] Raw response length: {len(raw)} chars")

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]

        result = json.loads(raw.strip())
        logger.info(f"[LLM] Parsed successfully: {len(result.get('sections', []))} sections generated")
        return {"success": True, "proposal": result}

    except json.JSONDecodeError as e:
        logger.error(f"[LLM] JSON parse error: {e}")
        logger.debug(f"[LLM] Raw content (first 500): {raw[:500]}")
        return {"success": False, "error": f"JSON parse error: {e}"}
    except Exception as e:
        logger.error(f"[LLM] Error: {e}")
        logger.error(traceback.format_exc())
        return {"success": False, "error": str(e)}


# =====================================================
# STEP 4: PDF GENERATION
# =====================================================

def generate_pdf(proposal_data: dict, output_path: str, template_meta: dict = None):
    logger.info(f"[PDF] Generating PDF: {output_path}")

    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        rightMargin=55, leftMargin=55,
        topMargin=45, bottomMargin=45
    )

    styles = getSampleStyleSheet()
    pw = A4[0] - 110

    custom_styles = {
        'CoverTitle': ParagraphStyle('CoverTitle', parent=styles['Title'],
            fontSize=26, spaceAfter=10, leading=32,
            textColor=colors.HexColor("#1a1a2e"), fontName="Helvetica-Bold"),
        'CoverSub': ParagraphStyle('CoverSub', parent=styles['Normal'],
            fontSize=16, spaceAfter=6, leading=20,
            textColor=colors.HexColor("#333333"), fontName="Helvetica-Bold"),
        'CoverMeta': ParagraphStyle('CoverMeta', parent=styles['Normal'],
            fontSize=11, leading=14,
            textColor=colors.HexColor("#888888"), fontName="Helvetica"),
        'StatNum': ParagraphStyle('StatNum', parent=styles['Normal'],
            fontSize=22, spaceAfter=2,
            textColor=colors.HexColor("#2471a3"), fontName="Helvetica-Bold"),
        'StatLabel': ParagraphStyle('StatLabel', parent=styles['Normal'],
            fontSize=10, spaceAfter=12,
            textColor=colors.HexColor("#666666"), fontName="Helvetica"),
        'SectionH1': ParagraphStyle('SectionH1', parent=styles['Heading1'],
            fontSize=16, spaceBefore=24, spaceAfter=8, leading=20,
            textColor=colors.HexColor("#2471a3"), fontName="Helvetica-Bold"),
        'SectionH2': ParagraphStyle('SectionH2', parent=styles['Heading2'],
            fontSize=13, spaceBefore=16, spaceAfter=6, leading=16,
            textColor=colors.HexColor("#2471a3"), fontName="Helvetica-BoldOblique"),
        'PBody': ParagraphStyle('PBody', parent=styles['BodyText'],
            fontSize=10, leading=14, spaceBefore=3, spaceAfter=6,
            alignment=TA_JUSTIFY, textColor=colors.HexColor("#333333"), fontName="Helvetica"),
        'PNumbered': ParagraphStyle('PNumbered', parent=styles['BodyText'],
            fontSize=10, leading=14, spaceBefore=3, spaceAfter=3,
            leftIndent=15, textColor=colors.HexColor("#333333"), fontName="Helvetica"),
        'PBullet': ParagraphStyle('PBullet', parent=styles['BodyText'],
            fontSize=10, leading=13, spaceBefore=2, spaceAfter=2,
            leftIndent=20, textColor=colors.HexColor("#333333"), fontName="Helvetica"),
        'PSubBullet': ParagraphStyle('PSubBullet', parent=styles['BodyText'],
            fontSize=9.5, leading=12, spaceBefore=1, spaceAfter=1,
            leftIndent=40, textColor=colors.HexColor("#555555"), fontName="Helvetica"),
        'TOCItem': ParagraphStyle('TOCItem', parent=styles['Normal'],
            fontSize=10, leading=18,
            textColor=colors.HexColor("#333333"), fontName="Helvetica"),
    }
    for name, style in custom_styles.items():
        styles.add(style)

    story = []
    title = proposal_data.get("proposal_title", "Business Proposal")
    sections = proposal_data.get("sections", [])
    company = (template_meta or {}).get("_company_name", "")
    today = datetime.date.today().strftime("%b %d, %Y")

    # Cover page
    story.append(Spacer(1, 60))
    story.append(Paragraph(title, styles['CoverTitle']))
    story.append(Spacer(1, 12))
    if company:
        story.append(Paragraph(company, styles['CoverSub']))
    story.append(Paragraph(f"{today} | Version 1.0", styles['CoverMeta']))
    story.append(Spacer(1, 40))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#2471a3")))
    story.append(Spacer(1, 20))

    for num, label in [("13+", "Years in Business"), ("93%", "Repeated Clients"),
                        ("150+", "Full-Time Experts"), ("4000+", "Projects Delivered")]:
        story.append(Paragraph(num, styles['StatNum']))
        story.append(HRFlowable(width="60%", thickness=0.5, color=colors.HexColor("#dddddd")))
        story.append(Paragraph(label, styles['StatLabel']))

    story.append(Spacer(1, 30))
    if company:
        story.append(Paragraph("COPYRIGHT NOTICE", styles['CoverSub']))
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            f"This document contains proprietary information about {company}. "
            f"No part of this document may be reproduced, stored, copied, or transmitted "
            f"in any form without the express consent of {company}. This document is intended "
            f"for internal circulation only.", styles['PBody']))

    story.append(PageBreak())

    # TOC
    story.append(Paragraph("Table of Contents", styles['SectionH1']))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#2471a3")))
    story.append(Spacer(1, 12))
    for sec in sections:
        t = sec.get("title", "")
        indent = "&nbsp;&nbsp;&nbsp;&nbsp;" if re.match(r'^\d+\.\d+', t) else ""
        story.append(Paragraph(f"{indent}{_escape(t)}", styles['TOCItem']))
    story.append(PageBreak())

    # Sections
    for sec in sections:
        sec_title = sec.get("title", "")
        sec_body = sec.get("body", "")
        sec_tables = sec.get("tables", [])

        is_sub = bool(re.match(r'^\d+\.\d+', sec_title))
        h_style = 'SectionH2' if is_sub else 'SectionH1'
        story.append(Paragraph(_escape(sec_title), styles[h_style]))
        if not is_sub:
            story.append(HRFlowable(width="100%", thickness=0.5,
                color=colors.HexColor("#2471a3"), spaceAfter=8))

        if sec_body:
            for line in sec_body.split("\n"):
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("|") or re.match(r'^\|[-|:\s]+\|$', stripped):
                    continue
                if re.match(r'^\d+\.\s', stripped):
                    num = stripped[:stripped.index('.') + 1]
                    rest = stripped[stripped.index('.') + 1:].strip()
                    story.append(Paragraph(f"<b>{_escape(num)}</b> {_escape(rest)}", styles['PNumbered']))
                elif re.match(r'^\d+\.\d+\.?\s', stripped):
                    story.append(Paragraph(_escape(stripped), styles['PSubBullet']))
                elif re.match(r'^[a-z]\.\s', stripped):
                    story.append(Paragraph(f"&nbsp;&nbsp;&nbsp;{_escape(stripped)}", styles['PSubBullet']))
                elif stripped.startswith("- ") or stripped.startswith("• "):
                    text = stripped.lstrip("-•").strip()
                    story.append(Paragraph(f"&bull;&nbsp;&nbsp;{_escape(text)}", styles['PBullet']))
                elif line.startswith("   - ") or line.startswith("   •"):
                    text = stripped.lstrip("-•").strip()
                    story.append(Paragraph(f"&#9702;&nbsp;&nbsp;{_escape(text)}", styles['PSubBullet']))
                else:
                    story.append(Paragraph(_escape(stripped), styles['PBody']))

        for tbl in (sec_tables or []):
            if not tbl or not tbl.get("headers"):
                continue
            _render_table(story, tbl, styles, pw)

        story.append(Spacer(1, 4))

    doc.build(story)
    logger.info(f"[PDF] Generated successfully: {output_path}")
    return output_path


def _render_table(story, tbl, styles, page_width):
    headers = tbl["headers"]
    rows = tbl.get("rows", [])
    col_count = len(headers)
    if col_count == 0:
        return

    story.append(Spacer(1, 8))
    cell_style = ParagraphStyle('Cell', parent=styles['Normal'],
        fontSize=8.5, leading=11, textColor=colors.HexColor("#333333"))
    hdr_style = ParagraphStyle('HdrCell', parent=styles['Normal'],
        fontSize=9, leading=11, textColor=colors.white, fontName="Helvetica-Bold")

    col_width = page_width / col_count
    table_data = [[Paragraph(_escape(h), hdr_style) for h in headers]]
    for row in rows:
        padded = row[:col_count] + [""] * max(0, col_count - len(row))
        table_data.append([Paragraph(_escape(str(c)), cell_style) for c in padded])

    t = Table(table_data, colWidths=[col_width] * col_count, repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1a2744")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))


def _escape(text: str) -> str:
    if not text:
        return ""
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    return text


# =====================================================
# ROUTES
# =====================================================

@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/upload")
async def upload_proposal(
    file: UploadFile = File(...),
    domain: str = Form(""),
    industry: str = Form(""),
    use_case: str = Form(""),
    client_size: str = Form(""),
    region: str = Form(""),
    complexity: str = Form("medium"),
    tags: str = Form(""),
):
    logger.info(f"[UPLOAD] File: {file.filename} | Domain: {domain} | Industry: {industry}")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    filepath = UPLOAD_DIR / file.filename
    with open(filepath, "wb") as f:
        content = await file.read()
        f.write(content)
    logger.info(f"[UPLOAD] Saved to {filepath} ({len(content)} bytes)")

    try:
        structure = extract_pdf_deep(str(filepath))
        metadata = {
            "domain": domain, "industry": industry, "use_case": use_case,
            "client_size": client_size, "region": region, "complexity": complexity,
            "tags": [t.strip() for t in tags.split(",") if t.strip()]
        }
        template = build_template_json(structure, metadata)

        json_path = TEMPLATE_DIR / f"{template['template_id']}.json"
        with open(json_path, "w") as f:
            json.dump(template, f, indent=2)
        logger.info(f"[UPLOAD] Template saved: {template['template_id']} ({template['metadata']['total_sections']} sections)")

        return {"success": True, "template_id": template["template_id"], "template": template}

    except Exception as e:
        logger.error(f"[UPLOAD] Error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/api/templates")
async def list_templates():
    templates = []
    for fname in sorted(os.listdir(TEMPLATE_DIR)):
        if fname.endswith(".json"):
            with open(TEMPLATE_DIR / fname) as f:
                t = json.load(f)
                templates.append({
                    "template_id": t["template_id"],
                    "filename": t["metadata"].get("filename", ""),
                    "domain": t["metadata"].get("domain", ""),
                    "industry": t["metadata"].get("industry", ""),
                    "use_case": t["metadata"].get("use_case", ""),
                    "total_sections": t["metadata"].get("total_sections", 0),
                    "total_pages": t["metadata"].get("total_pages", 0)
                })
    logger.info(f"[TEMPLATES] Listed {len(templates)} templates")
    return {"templates": templates}


@app.get("/api/template/{template_id}")
async def get_template(template_id: str):
    json_path = TEMPLATE_DIR / f"{template_id}.json"
    if not json_path.exists():
        raise HTTPException(404, "Template not found")
    with open(json_path) as f:
        return json.load(f)


@app.post("/api/generate")
async def generate(data: dict):
    template_id = data.get("template_id")
    user_input = data.get("user_input", {})
    logger.info(f"[GENERATE] Template: {template_id} | Client: {user_input.get('client_name', 'N/A')}")

    if not template_id:
        raise HTTPException(400, "template_id is required")

    json_path = TEMPLATE_DIR / f"{template_id}.json"
    if not json_path.exists():
        raise HTTPException(404, "Template not found")

    with open(json_path) as f:
        template = json.load(f)

    result = generate_proposal(template, user_input)
    if not result["success"]:
        logger.error(f"[GENERATE] LLM failed: {result['error']}")
        raise HTTPException(500, result["error"])

    proposal = result["proposal"]

    output_filename = f"proposal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    output_path = OUTPUT_DIR / output_filename

    try:
        meta = template.get("metadata", {})
        meta["_company_name"] = user_input.get("company_name", "")
        generate_pdf(proposal, str(output_path), meta)
    except Exception as e:
        logger.error(f"[GENERATE] PDF generation error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(500, f"PDF generation failed: {e}")

    proposal_json_path = OUTPUT_DIR / output_filename.replace(".pdf", ".json")
    with open(proposal_json_path, "w") as f:
        json.dump(proposal, f, indent=2)

    logger.info(f"[GENERATE] Proposal generated: {output_filename}")
    return {
        "success": True,
        "proposal": proposal,
        "pdf_url": f"/api/download/{output_filename}",
        "json_url": f"/api/download/{output_filename.replace('.pdf', '.json')}"
    }


@app.get("/api/download/{filename}")
async def download(filename: str):
    filepath = OUTPUT_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(str(filepath), filename=filename)


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("ProposalForge v4 — Starting...")
    logger.info(f"Upload dir:   {UPLOAD_DIR}")
    logger.info(f"Output dir:   {OUTPUT_DIR}")
    logger.info(f"Template dir: {TEMPLATE_DIR}")
    logger.info(f"OpenAI key:   {'SET' if openai.api_key else 'NOT SET'}")
    logger.info("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=5000, log_level="info")
