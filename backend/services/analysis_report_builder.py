"""
backend/services/analysis_report_builder.py

Report builder for Analysis Modules.

Follows the same pattern as the main report_builder.py, but uses a
flexible layout schema so it can render reports for ANY analysis module
without needing code changes.

The module provides the content via get_report_data(), the builder
provides the formatting and .docx assembly.

Change from uploaded version:
    REPORTS_DIR now points to backend/storage/reports (same directory as
    the main report_builder.py) so the download endpoint in
    analysis_routes.py can serve the file from a consistently mounted
    volume across all containers. The shared_workspace/reports path was
    inconsistent with the /analysis/report/{job_id} endpoint's volume.
"""

import logging
import os
from datetime import datetime
from typing import Dict, Any, List

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

logger = logging.getLogger(__name__)

# Aligns with the main report_builder.py and the volume mounted in
# docker-compose.yml: ./backend/storage/reports:/app/backend/storage/reports
REPORTS_DIR = os.path.abspath("backend/storage/reports")

# Colour palette (matching main report)
_COL_HEADER = "2C3E50"
_COL_ALT    = "ECF0F1"
_COL_WHITE  = "FFFFFF"
_COL_RULE   = "2C3E50"


class AnalysisReportBuilder:
    """
    Builds a .docx report from a module's get_report_data() output.
    """

    def build(self, report_data: Dict[str, Any], job_id: str, module_name: str) -> str:
        """
        Build the report.

        Args:
            report_data: Structured data from module.get_report_data()
            job_id: Celery task ID (used for filename)
            module_name: Module slug

        Returns:
            Absolute path to the saved .docx file.
        """
        os.makedirs(REPORTS_DIR, exist_ok=True)

        doc = Document()
        self._set_margins(doc)

        title    = report_data.get("title",    f"Analysis Report: {module_name}")
        subtitle = report_data.get("subtitle", "")

        self._add_cover_page(doc, title, subtitle, report_data.get("config_table", []))

        sections = report_data.get("sections", [])
        for i, section in enumerate(sections, start=1):
            heading  = section.get("heading",  f"Section {i}")
            sec_type = section.get("type",     "text")
            data     = section.get("data")

            doc.add_heading(f"{i}. {heading}", level=1)

            if sec_type == "text":
                self._add_text_section(doc, data)
            elif sec_type == "metrics_table":
                self._add_metrics_table(doc, data)
            elif sec_type == "image_grid":
                self._add_image_grid(doc, data)
            else:
                doc.add_paragraph(f"[Unsupported section type: {sec_type}]")

            doc.add_page_break()

        output_path = os.path.join(REPORTS_DIR, f"{job_id}.docx")
        doc.save(output_path)
        logger.info(f"[AnalysisReportBuilder] Saved: {output_path}")
        return output_path

    # ----------------------------------------------------------
    # Formatting Helpers
    # ----------------------------------------------------------

    @staticmethod
    def _set_margins(doc: Document) -> None:
        section = doc.sections[0]
        section.top_margin    = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin   = Inches(1.1)
        section.right_margin  = Inches(1.1)

    @staticmethod
    def _shade_cell(cell, fill_hex: str) -> None:
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd  = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  fill_hex)
        tcPr.append(shd)

    @staticmethod
    def _set_cell_width(cell, width_inches: float) -> None:
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        for existing in tcPr.findall(qn("w:tcW")):
            tcPr.remove(existing)
        tcW = OxmlElement("w:tcW")
        tcW.set(qn("w:w"),    str(int(width_inches * 1440)))
        tcW.set(qn("w:type"), "dxa")
        tcPr.append(tcW)

    @staticmethod
    def _add_horizontal_rule(doc: Document) -> None:
        para  = doc.add_paragraph()
        pPr   = para._p.get_or_add_pPr()
        pBdr  = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"),   "single")
        bottom.set(qn("w:sz"),    "6")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), _COL_RULE)
        pBdr.append(bottom)
        pPr.append(pBdr)

    # ----------------------------------------------------------
    # Section Renderers
    # ----------------------------------------------------------

    def _add_cover_page(
        self,
        doc: Document,
        title: str,
        subtitle: str,
        config_table: List[tuple],
    ) -> None:
        for _ in range(5):
            doc.add_paragraph()

        t  = doc.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tr = t.add_run(title)
        tr.font.size      = Pt(24)
        tr.font.bold      = True
        tr.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

        if subtitle:
            s  = doc.add_paragraph()
            s.alignment = WD_ALIGN_PARAGRAPH.CENTER
            sr = s.add_run(subtitle)
            sr.font.size      = Pt(13)
            sr.font.color.rgb = RGBColor(0x55, 0x6B, 0x82)

        doc.add_paragraph()
        self._add_horizontal_rule(doc)
        doc.add_paragraph()

        if config_table:
            table = doc.add_table(rows=len(config_table), cols=2)
            table.style = "Table Grid"
            for i, (label, value) in enumerate(config_table):
                lc = table.rows[i].cells[0]
                vc = table.rows[i].cells[1]

                lc.text = str(label)
                self._set_cell_width(lc, 2.0)
                self._shade_cell(lc, _COL_ALT)
                r = lc.paragraphs[0].runs[0]
                r.bold       = True
                r.font.size  = Pt(10)

                vc.text = str(value)
                self._set_cell_width(vc, 4.0)
                r2 = vc.paragraphs[0].runs[0]
                r2.font.size = Pt(10)

        for _ in range(4):
            doc.add_paragraph()

        d  = doc.add_paragraph()
        d.alignment = WD_ALIGN_PARAGRAPH.CENTER
        dr = d.add_run(
            f"Generated: {datetime.now().strftime('%B %d, %Y  —  %H:%M UTC')}"
        )
        dr.font.size      = Pt(9)
        dr.italic         = True
        dr.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

        doc.add_page_break()

    def _add_text_section(self, doc: Document, text: str) -> None:
        if not text:
            return

        for block in text.split("\n\n"):
            if not block.strip():
                continue
            para  = doc.add_paragraph()
            parts = block.split("**")
            for i, part in enumerate(parts):
                if not part:
                    continue
                run      = para.add_run(part)
                run.bold = (i % 2 == 1)
                run.font.size = Pt(11)

    def _add_metrics_table(self, doc: Document, data: List[dict]) -> None:
        """
        data: List of dicts, e.g., [{"Metric": "Accuracy", "Value": "0.95"}, ...]
        """
        if not data:
            doc.add_paragraph("No metrics available.")
            return

        headers = list(data[0].keys())
        table   = doc.add_table(rows=1 + len(data), cols=len(headers))
        table.style = "Table Grid"

        # Header row
        hdr_cells = table.rows[0].cells
        for j, text in enumerate(headers):
            self._shade_cell(hdr_cells[j], _COL_HEADER)
            hdr_cells[j].text = str(text)
            run = hdr_cells[j].paragraphs[0].runs[0]
            run.bold           = True
            run.font.size      = Pt(10)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Data rows
        for i, row_data in enumerate(data, start=1):
            cells = table.rows[i].cells
            if i % 2 == 0:
                for c in cells:
                    self._shade_cell(c, _COL_ALT)

            for j, key in enumerate(headers):
                cells[j].text = str(row_data.get(key, ""))
                run = cells[j].paragraphs[0].runs[0]
                run.font.size = Pt(10)
                if j == 0:
                    run.bold = True

    def _add_image_grid(self, doc: Document, data: List[dict]) -> None:
        """
        data: List of dicts:
            {"title": "...", "images": [{"path": "...", "caption": "..."}, ...]}

        Uses the "path" key (absolute filesystem path) written by the module's
        _build_summary(). The "url" key (HTTP path) is for the frontend only.
        """
        if not data:
            doc.add_paragraph("No images available.")
            return

        for group in data:
            if "title" in group:
                p = doc.add_paragraph()
                r = p.add_run(group["title"])
                r.bold       = True
                r.font.size  = Pt(11)

            images = group.get("images", [])
            if not images:
                continue

            # Create a table for side-by-side images (max 2 per row)
            cols = min(2, len(images))
            rows = (len(images) + 1) // 2

            table = doc.add_table(rows=rows * 2, cols=cols)
            table.style = "Table Grid"

            for i, img_item in enumerate(images):
                row_idx = (i // 2) * 2
                col_idx = i % 2

                img_path = img_item.get("path")   # filesystem path for docx embedding
                caption  = img_item.get("caption", "")

                # Image cell
                img_cell = table.cell(row_idx, col_idx)
                img_para = img_cell.paragraphs[0]
                img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                img_run  = img_para.add_run()

                if img_path and os.path.isfile(img_path):
                    try:
                        img_run.add_picture(img_path, width=Inches(2.5))
                    except Exception as exc:
                        logger.warning(
                            f"[AnalysisReportBuilder] Could not embed {img_path}: {exc}"
                        )
                        img_cell.text = f"[Image error: {caption}]"
                else:
                    img_cell.text = f"[Image not found: {caption}]"

                # Caption cell
                cap_cell = table.cell(row_idx + 1, col_idx)
                self._shade_cell(cap_cell, _COL_ALT)
                cap_para = cap_cell.paragraphs[0]
                cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap_run  = cap_para.add_run(caption)
                cap_run.italic     = True
                cap_run.font.size  = Pt(9)

            doc.add_paragraph()