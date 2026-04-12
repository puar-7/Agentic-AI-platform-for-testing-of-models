"""
backend/services/report_builder.py

Generates a structured multi-page .docx evaluation report using python-docx.

Design principles:
  - Stateless: all data is passed to build(); no instance state persists.
  - Extensible: adding new metrics / models / datasets requires only updating
    the registry dicts at the top of this file. No logic changes needed.
  - Safe: every image embed is wrapped in try/except; a missing image
    inserts a placeholder text and never crashes the build.

Page layout:
  Page 1  — Cover page
  Page 2  — Experiment configuration table
  Page 3  — Retrieval metrics table
  Page 4  — Explainability visualisations (image pairs)
  Page 5  — LLM analytical assessment
"""

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------
# Storage paths
# ---------------------------------------------------------------
REPORTS_DIR = os.path.abspath("backend/storage/reports")
SHARED_OUTPUTS_DIR = os.path.abspath(
    "backend/storage/shared_workspace/outputs"
)

# ---------------------------------------------------------------
# Metric registry
# key -> (display_name, description, is_percentage)
#
# To add a new metric (e.g. faithfulness, localization):
#   Insert one line here. Nothing else changes.
# ---------------------------------------------------------------
METRIC_REGISTRY: Dict[str, Tuple[str, str, bool]] = {
    "top1_accuracy": (
        "Top-1 Accuracy",
        "Proportion of queries where the closest retrieved result "
        "shares the correct identity.",
        True,
    ),
    "top5_accuracy": (
        "Top-5 Accuracy",
        "Proportion of queries where at least one of the top-5 "
        "retrieved results shares the correct identity.",
        True,
    ),
    "mrr": (
        "Mean Reciprocal Rank (MRR)",
        "Average of the reciprocal ranks of the first correct match "
        "across all queries. Range [0, 1]; higher is better.",
        False,
    ),
    "self_top1_accuracy": (
        "Self Top-1 Accuracy",
        "Proportion of queries where the model retrieves itself as the "
        "closest match. Used for flat datasets without identity labels.",
        True,
    ),
    "avg_top2_score": (
        "Avg. Top-2 Similarity Score",
        "Average raw similarity score of the second-closest retrieved "
        "result. Indicates proximity of non-matching embeddings.",
        False,
    ),
    "avg_similarity_gap": (
        "Avg. Similarity Gap",
        "Average difference between top-1 and top-2 similarity scores. "
        "Higher values indicate stronger separability of the embedding space.",
        False,
    ),
    # --- Future metrics (add here when implemented) ---
    # "faithfulness":  ("Faithfulness",       "...", False),
    # "localization":  ("Localization Score", "...", False),
    # "reliability":   ("Reliability",        "...", False),
}

# ---------------------------------------------------------------
# Display registries
# Extend these when you add new models / datasets / explainers.
# ---------------------------------------------------------------
MODEL_DISPLAY: Dict[str, str] = {
    "RESNET":   "ResNet-50 (ImageNet pretrained — identity embedding via fc removal)",
    "FACENET":  "FaceNet / InceptionResnetV1 (VGGFace2 pretrained)",
    # White-box models (for future use)
    "GRADCAM_RESNET":  "ResNet-50 with GradCAM",
    "IG_RESNET":       "ResNet-50 with Integrated Gradients",
}

DATASET_DISPLAY: Dict[str, str] = {
    "CELEBA":   "CelebA — large-scale celebrity face attributes dataset",
    "VGGFACE2": "VGGFace2 — large-scale identity-based face recognition benchmark",
    "DIGIFACE": "DigiFace-1M — large-scale synthetic face recognition dataset",
    "LFW":      "Labeled Faces in the Wild (LFW) — face verification benchmark",
}

EXPLAINER_DISPLAY: Dict[str, str] = {
    "LIME":                "LIME — Local Interpretable Model-agnostic Explanations",
    "SHAP":                "SHAP — SHapley Additive exPlanations",
    "RISE":                "RISE — Randomized Input Sampling for Explanation",
    "GRADCAM":             "GradCAM — Gradient-weighted Class Activation Mapping (white-box)",
    "INTEGRATED_GRADIENTS":"Integrated Gradients (white-box, attribution method)",
}

SIMILARITY_DISPLAY: Dict[str, str] = {
    "COSINE":    "Cosine Similarity (L2-normalised inner product)",
    "EUCLIDEAN": "Euclidean Distance (L2 norm, negated for ranking)",
}

EXECUTION_MODE_DISPLAY: Dict[str, str] = {
    "white": "White-Box Analysis only",
    "black": "Black-Box Analysis only",
    "both":  "White-Box and Black-Box Analysis",
}

# ---------------------------------------------------------------
# Colour palette  (hex strings, no leading #)
# ---------------------------------------------------------------
_COL_HEADER = "2C3E50"   # dark navy — table headers
_COL_ALT    = "ECF0F1"   # light grey — alternate rows
_COL_WHITE  = "FFFFFF"   # white text on dark header
_COL_BLUE   = "2980B9"   # accent blue — metric values
_COL_RULE   = "2C3E50"   # horizontal rule colour


# =============================================================
# ReportBuilder
# =============================================================

class ReportBuilder:
    """
    Assembles a multi-page .docx evaluation report and saves it to disk.

    Usage::

        builder = ReportBuilder()
        path = builder.build(
            config        = {...},
            metric_values = {...},
            images        = [...],
            analysis_text = "...",
            report_id     = "abc123",
        )
    """

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------

    def build(
        self,
        config: Dict[str, Any],
        metric_values: Dict[str, float],
        images: List[Dict[str, str]],
        analysis_text: str,
        report_id: str,
        white_box_result: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Build the full .docx report.

        Args:
            config:           Dict with keys: dataset_name, model_name,
                              similarity, explainer, execution_mode,
                              target_variable, spurious_attribute.
            metric_values:    Flat dict of {metric_key: float_value}.
            images:           List of {image_id, overlay_url, heatmap_url}
                              as returned by adapter.harvest_results().
            analysis_text:    LLM-generated analytical text (already
                              stripped of <think> tags).
            report_id:        Unique string used as the filename stem.
            white_box_result: Optional dict with white-box result data.

        Returns:
            Absolute path to the saved .docx file.

        Raises:
            This method does NOT raise — all exceptions are caught and
            logged. If a section fails, the document is still saved with
            an error note in that section.
        """
        os.makedirs(REPORTS_DIR, exist_ok=True)

        doc = Document()
        self._set_margins(doc)

        try:
            self._add_cover_page(doc, config)
        except Exception as exc:
            logger.error(f"[ReportBuilder] cover page failed: {exc}")
            doc.add_paragraph("[Cover page generation error]")
            doc.add_page_break()

        try:
            self._add_config_section(doc, config)
        except Exception as exc:
            logger.error(f"[ReportBuilder] config section failed: {exc}")
            doc.add_paragraph("[Configuration section generation error]")
            doc.add_page_break()

        try:
            self._add_metrics_section(doc, metric_values, config)
        except Exception as exc:
            logger.error(f"[ReportBuilder] metrics section failed: {exc}")
            doc.add_paragraph("[Metrics section generation error]")
            doc.add_page_break()

        try:
            self._add_images_section(doc, images, config)
        except Exception as exc:
            logger.error(f"[ReportBuilder] images section failed: {exc}")
            doc.add_paragraph("[Visualisations section generation error]")
            doc.add_page_break()

        try:
            self._add_analysis_section(doc, analysis_text, white_box_result)
        except Exception as exc:
            logger.error(f"[ReportBuilder] analysis section failed: {exc}")
            doc.add_paragraph("[Analysis section generation error]")

        output_path = os.path.join(REPORTS_DIR, f"{report_id}.docx")
        doc.save(output_path)
        logger.info(f"[ReportBuilder] Saved: {output_path}")
        return output_path

    # ----------------------------------------------------------
    # Page setup
    # ----------------------------------------------------------

    @staticmethod
    def _set_margins(doc: Document) -> None:
        section = doc.sections[0]
        section.top_margin    = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin   = Inches(1.1)
        section.right_margin  = Inches(1.1)

    # ----------------------------------------------------------
    # Page 1 — Cover
    # ----------------------------------------------------------

    def _add_cover_page(self, doc: Document, config: Dict[str, Any]) -> None:
        # Vertical breathing room
        for _ in range(5):
            doc.add_paragraph()

        # ── Main title ────────────────────────────────────────
        t = doc.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tr = t.add_run("XAI Evaluation Report")
        tr.font.size  = Pt(28)
        tr.font.bold  = True
        tr.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

        # ── Subtitle ──────────────────────────────────────────
        mode    = config.get("execution_mode", "")
        dataset = config.get("dataset_name",   "")
        model   = config.get("model_name",     "")
        subtitle = (
            f"Face Recognition — "
            f"{EXECUTION_MODE_DISPLAY.get(mode, mode.title())}  |  "
            f"{dataset} / {model}"
        )
        s = doc.add_paragraph()
        s.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sr = s.add_run(subtitle)
        sr.font.size  = Pt(13)
        sr.font.color.rgb = RGBColor(0x55, 0x6B, 0x82)

        doc.add_paragraph()
        self._add_horizontal_rule(doc)
        doc.add_paragraph()

        # ── Summary metadata table ────────────────────────────
        fields = [
            ("Dataset",
             DATASET_DISPLAY.get(dataset, dataset)),
            ("Model",
             MODEL_DISPLAY.get(model, model)),
            ("Similarity Metric",
             SIMILARITY_DISPLAY.get(config.get("similarity", ""), config.get("similarity", "—"))),
            ("Explainability Method",
             EXPLAINER_DISPLAY.get(config.get("explainer", ""), config.get("explainer", "—"))),
            ("Execution Mode",
             EXECUTION_MODE_DISPLAY.get(mode, mode)),
        ]
        if config.get("target_variable"):
            fields.append(("Target Variable", config["target_variable"]))
        if config.get("spurious_attribute"):
            fields.append(("Spurious Attribute", config["spurious_attribute"]))

        table = doc.add_table(rows=len(fields), cols=2)
        table.style = "Table Grid"
        for i, (label, value) in enumerate(fields):
            lc = table.rows[i].cells[0]
            vc = table.rows[i].cells[1]

            lc.text = label
            self._set_cell_width(lc, 2.0)
            self._shade_cell(lc, _COL_ALT)
            r = lc.paragraphs[0].runs[0]
            r.bold = True
            r.font.size = Pt(10)

            vc.text = value
            self._set_cell_width(vc, 4.0)
            r2 = vc.paragraphs[0].runs[0]
            r2.font.size = Pt(10)

        # ── Date at bottom ────────────────────────────────────
        for _ in range(5):
            doc.add_paragraph()

        d = doc.add_paragraph()
        d.alignment = WD_ALIGN_PARAGRAPH.CENTER
        dr = d.add_run(
            f"Generated: {datetime.now().strftime('%B %d, %Y  —  %H:%M UTC')}"
        )
        dr.font.size  = Pt(9)
        dr.italic     = True
        dr.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

        doc.add_page_break()

    # ----------------------------------------------------------
    # Page 2 — Experiment Configuration
    # ----------------------------------------------------------

    def _add_config_section(self, doc: Document, config: Dict[str, Any]) -> None:
        doc.add_heading("1. Experiment Configuration", level=1)

        p = doc.add_paragraph(
            "The table below records the complete configuration submitted "
            "for this evaluation run."
        )
        p.paragraph_format.space_after = Pt(8)

        rows_data = [
            # (Parameter, Value, Description)
            ("Parameter",        "Value",                                   "Description"),
            ("Dataset",
             config.get("dataset_name", "—"),
             DATASET_DISPLAY.get(config.get("dataset_name", ""), "—")),
            ("Model",
             config.get("model_name", "—"),
             MODEL_DISPLAY.get(config.get("model_name", ""), "—")),
            ("Execution Mode",
             config.get("execution_mode", "—"),
             EXECUTION_MODE_DISPLAY.get(config.get("execution_mode", ""), "—")),
            ("Similarity Metric",
             config.get("similarity", "COSINE"),
             SIMILARITY_DISPLAY.get(config.get("similarity", ""), "—")),
            ("Explainability Method",
             config.get("explainer", "LIME"),
             EXPLAINER_DISPLAY.get(config.get("explainer", ""), "—")),
            ("Target Variable",
             config.get("target_variable") or "N/A",
             "Classification target (reserved for future use)"),
            ("Spurious Attribute",
             config.get("spurious_attribute") or "N/A",
             "Potential confounding attribute for bias analysis"),
        ]

        table = doc.add_table(rows=len(rows_data), cols=3)
        table.style = "Table Grid"

        for i, (param, value, desc) in enumerate(rows_data):
            cells = table.rows[i].cells
            if i == 0:
                # Header row
                for j, text in enumerate((param, value, desc)):
                    self._shade_cell(cells[j], _COL_HEADER)
                    cells[j].text = text
                    run = cells[j].paragraphs[0].runs[0]
                    run.bold = True
                    run.font.size = Pt(10)
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                self._set_cell_width(cells[0], 1.6)
                self._set_cell_width(cells[1], 1.4)
                self._set_cell_width(cells[2], 3.2)
            else:
                # Data rows — shade label column
                self._shade_cell(cells[0], _COL_ALT)
                cells[0].text = param
                run0 = cells[0].paragraphs[0].runs[0]
                run0.bold = True
                run0.font.size = Pt(10)

                cells[1].text = value
                cells[1].paragraphs[0].runs[0].font.size = Pt(10)

                cells[2].text = desc
                run2 = cells[2].paragraphs[0].runs[0]
                run2.font.size  = Pt(9)
                run2.italic     = True

                self._set_cell_width(cells[0], 1.6)
                self._set_cell_width(cells[1], 1.4)
                self._set_cell_width(cells[2], 3.2)

        doc.add_page_break()

    # ----------------------------------------------------------
    # Page 3 — Retrieval Metrics
    # ----------------------------------------------------------

    def _add_metrics_section(
        self,
        doc: Document,
        metric_values: Dict[str, float],
        config: Dict[str, Any],
    ) -> None:
        doc.add_heading("2. Retrieval Metrics", level=1)

        if not metric_values:
            doc.add_paragraph(
                "No retrieval metrics are available for this run. "
                "Metrics are populated only after a successful black-box "
                "pipeline execution (embedding extraction → FAISS indexing "
                "→ evaluation)."
            )
            doc.add_page_break()
            return

        similarity = config.get("similarity", "COSINE")
        p = doc.add_paragraph(
            f"Evaluation was performed using "
            f"{SIMILARITY_DISPLAY.get(similarity, similarity)}. "
            "Metrics were computed over a random sample of query images "
            "from the dataset (self-matches excluded)."
        )
        p.paragraph_format.space_after = Pt(8)

        # Header + one row per metric
        table = doc.add_table(rows=1 + len(metric_values), cols=3)
        table.style = "Table Grid"

        # Header row
        hdr = table.rows[0].cells
        for j, text in enumerate(("Metric", "Value", "Description")):
            self._shade_cell(hdr[j], _COL_HEADER)
            hdr[j].text = text
            run = hdr[j].paragraphs[0].runs[0]
            run.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        self._set_cell_width(hdr[0], 1.8)
        self._set_cell_width(hdr[1], 0.9)
        self._set_cell_width(hdr[2], 3.5)

        # Data rows
        for row_i, (key, value) in enumerate(metric_values.items(), start=1):
            display_name, description, is_pct = METRIC_REGISTRY.get(
                key,
                (key.replace("_", " ").title(), "—", False),
            )
            formatted = f"{value * 100:.2f}%" if is_pct else f"{value:.4f}"

            cells = table.rows[row_i].cells

            # Alternate row shading
            if row_i % 2 == 0:
                for c in cells:
                    self._shade_cell(c, _COL_ALT)

            cells[0].text = display_name
            run0 = cells[0].paragraphs[0].runs[0]
            run0.bold = True
            run0.font.size = Pt(10)
            self._set_cell_width(cells[0], 1.8)

            cells[1].text = formatted
            run1 = cells[1].paragraphs[0].runs[0]
            run1.bold = True
            run1.font.size = Pt(10)
            run1.font.color.rgb = RGBColor(0x29, 0x80, 0xB9)
            self._set_cell_width(cells[1], 0.9)

            cells[2].text = description
            run2 = cells[2].paragraphs[0].runs[0]
            run2.font.size = Pt(9)
            run2.italic    = True
            self._set_cell_width(cells[2], 3.5)

        doc.add_page_break()

    # ----------------------------------------------------------
    # Page 4 — Explainability Visualisations
    # ----------------------------------------------------------

    def _add_images_section(
        self,
        doc: Document,
        images: List[Dict[str, str]],
        config: Dict[str, Any],
    ) -> None:
        explainer_key  = config.get("explainer", "LIME")
        explainer_full = EXPLAINER_DISPLAY.get(explainer_key, explainer_key)

        doc.add_heading("3. Explainability Visualisations", level=1)

        if not images:
            doc.add_paragraph(
                f"No explainability images are available for this run. "
                f"Images are generated during black-box execution with "
                f"{explainer_full}."
            )
            doc.add_page_break()
            return

        p = doc.add_paragraph(
            f"The following samples were produced by {explainer_full}. "
            "Each row shows the overlay image (highlighted superpixel "
            "regions that most influenced the similarity score) alongside "
            "the importance heatmap (jet colourmap: warm = high contribution, "
            "cool = low contribution)."
        )
        p.paragraph_format.space_after = Pt(10)

        for img in images:
            image_id   = img.get("image_id", "unknown")
            overlay_fs = self._url_to_fs_path(img.get("overlay_url", ""))
            heatmap_fs = self._url_to_fs_path(img.get("heatmap_url", ""))

            # Sample label
            lp  = doc.add_paragraph()
            lrun = lp.add_run(f"Sample:  {image_id}")
            lrun.bold      = True
            lrun.font.size = Pt(10)
            lp.paragraph_format.space_before = Pt(6)
            lp.paragraph_format.space_after  = Pt(2)

            # 2-column image table
            img_tbl = doc.add_table(rows=2, cols=2)
            img_tbl.style = "Table Grid"

            pairs = [
                (overlay_fs, "LIME Overlay"),
                (heatmap_fs, "Importance Heatmap"),
            ]

            for col_i, (fs_path, col_label) in enumerate(pairs):
                # Image cell (row 0)
                img_cell = img_tbl.cell(0, col_i)
                img_para = img_cell.paragraphs[0]
                img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                img_run  = img_para.add_run()

                if fs_path and os.path.isfile(fs_path):
                    try:
                        img_run.add_picture(fs_path, width=Inches(2.7))
                    except Exception as exc:
                        logger.warning(
                            f"[ReportBuilder] Could not embed {fs_path}: {exc}"
                        )
                        img_cell.text = f"[Image unavailable: {col_label}]"
                else:
                    img_cell.text = f"[Image not found: {col_label}]"
                    if fs_path:
                        logger.warning(
                            f"[ReportBuilder] File not found: {fs_path}"
                        )

                # Caption cell (row 1)
                cap_cell = img_tbl.cell(1, col_i)
                self._shade_cell(cap_cell, _COL_ALT)
                cap_para = cap_cell.paragraphs[0]
                cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap_run  = cap_para.add_run(col_label)
                cap_run.italic     = True
                cap_run.font.size  = Pt(9)

            # Spacer between samples
            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)

        doc.add_page_break()

    # ----------------------------------------------------------
    # Page 5 — LLM Analytical Assessment
    # ----------------------------------------------------------

    def _add_analysis_section(
        self,
        doc: Document,
        analysis_text: str,
        white_box_result: Optional[Dict[str, Any]] = None,
    ) -> None:
        doc.add_heading("4. Analytical Assessment", level=1)

        intro = doc.add_paragraph(
            "The following analysis was produced by an LLM research assistant "
            "trained to interpret quantitative XAI pipeline results. "
            "This section provides interpretation and research insights — "
            "not a reiteration of the numbers already presented above."
        )
        intro.paragraph_format.space_after = Pt(10)

        if not analysis_text:
            doc.add_paragraph(
                "Analysis unavailable: the LLM did not return a response "
                "for this run."
            )
            return

        # --------------------------------------------------
        # Parse LLM output into heading / paragraph blocks.
        # Expected structure (from our prompt):
        #   **1. Retrieval Quality Assessment**
        #   <paragraph text>
        #   **2. Explainability Coherence**
        #   ...
        # --------------------------------------------------
        # Group lines into blocks separated by blank lines
        blocks: List[str] = []
        current_lines: List[str] = []

        for raw_line in analysis_text.split("\n"):
            stripped = raw_line.strip()
            if stripped == "":
                if current_lines:
                    blocks.append("\n".join(current_lines))
                    current_lines = []
            else:
                current_lines.append(stripped)

        if current_lines:
            blocks.append("\n".join(current_lines))

        for block in blocks:
            if not block.strip():
                continue

            first_line = block.split("\n")[0].strip()
            rest_lines = "\n".join(block.split("\n")[1:]).strip()

            # Detect heading patterns:
            #   **1. Section Title**
            #   ### Section Title
            #   ## Section Title
            is_bold_heading = (
                first_line.startswith("**")
                and first_line.endswith("**")
                and len(first_line) < 160
            )
            is_hash_heading = first_line.startswith("#") and len(first_line) < 160

            if is_bold_heading or is_hash_heading:
                heading_text = (
                    first_line.strip("*").strip("#").strip()
                )
                doc.add_heading(heading_text, level=2)
                if rest_lines:
                    self._add_mixed_paragraph(doc, rest_lines)
            else:
                self._add_mixed_paragraph(doc, block)

        # --------------------------------------------------
        # Append white-box note if applicable
        # --------------------------------------------------
        if white_box_result and white_box_result.get("status") == "success":
            doc.add_paragraph()
            doc.add_heading("White-Box Analysis Note", level=2)
            doc.add_paragraph(
                "White-box analysis was included in this run. Current "
                "results are placeholder outputs. Full gradient-based "
                "methods (GradCAM, Integrated Gradients) are pending "
                "implementation and will appear here in future runs."
            )

    # ----------------------------------------------------------
    # XML / formatting helpers
    # ----------------------------------------------------------

    @staticmethod
    def _shade_cell(cell, fill_hex: str) -> None:
        """Apply background shading to a table cell via XML."""
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd  = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  fill_hex)
        tcPr.append(shd)

    @staticmethod
    def _set_cell_width(cell, width_inches: float) -> None:
        """Set preferred cell width (in inches) via XML."""
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        # Remove any existing tcW element
        for existing in tcPr.findall(qn("w:tcW")):
            tcPr.remove(existing)
        tcW = OxmlElement("w:tcW")
        # 1 inch = 1440 twips (dxa units)
        tcW.set(qn("w:w"),    str(int(width_inches * 1440)))
        tcW.set(qn("w:type"), "dxa")
        tcPr.append(tcW)

    @staticmethod
    def _add_horizontal_rule(doc: Document) -> None:
        """Draw a thin horizontal line using paragraph border XML."""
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

    @staticmethod
    def _add_mixed_paragraph(doc: Document, text: str) -> None:
        """
        Add a paragraph that may contain **bold** markers.
        Splits on '**' and alternates normal / bold runs.
        """
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(6)
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            run = para.add_run(part)
            run.bold       = (i % 2 == 1)  # odd segments are between ** pairs
            run.font.size  = Pt(11)

    def _url_to_fs_path(self, url: str) -> str:
        """
        Map a URL path such as '/outputs/heatmaps/overlays/x.jpg' to the
        corresponding filesystem path under SHARED_OUTPUTS_DIR.

        The adapter stores images at:
            {SHARED_OUTPUTS_DIR}/heatmaps/overlays/x.jpg
        and exposes them via FastAPI's static mount at /outputs.

        So: strip the '/outputs' prefix, then join with SHARED_OUTPUTS_DIR.
        """
        if not url:
            return ""
        if url.startswith("/outputs"):
            relative = url[len("/outputs"):].lstrip("/")
        else:
            relative = url.lstrip("/")
        return os.path.join(SHARED_OUTPUTS_DIR, relative)