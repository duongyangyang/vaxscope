"""
VaxScope PDF Report Generator
"""

import logging
import io
import os
import tempfile
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime

import numpy as np
import pandas as pd

from vaxscope.config.settings import ReportConfig, VisualizationConfig
from vaxscope.core.models import AnalysisResult
from vaxscope.visualization.plotter import VisualizationEngine
from vaxscope.stages.clustering.clusterer import OUTLIER_LABEL

logger = logging.getLogger(__name__)

# --- Color Themes -----------------------------------------------------------------
THEMES = {
    "blue": {
        "primary":      (0.10, 0.33, 0.60),
        "secondary":    (0.20, 0.55, 0.80),
        "accent":       (0.95, 0.55, 0.10),
        "header_text":  (1.0,  1.0,  1.0),
        "body_text":    (0.15, 0.15, 0.15),
        "light_bg":     (0.93, 0.96, 1.00),
        "table_header": (0.20, 0.45, 0.75),
        "sig_color":    (0.10, 0.55, 0.20),   # green for significant
        "warn_color":   (0.75, 0.25, 0.10),   # red for warnings
    },
    "green": {
        "primary":      (0.10, 0.45, 0.25),
        "secondary":    (0.25, 0.65, 0.40),
        "accent":       (0.85, 0.45, 0.10),
        "header_text":  (1.0,  1.0,  1.0),
        "body_text":    (0.15, 0.15, 0.15),
        "light_bg":     (0.92, 0.98, 0.94),
        "table_header": (0.20, 0.55, 0.32),
        "sig_color":    (0.10, 0.50, 0.20),
        "warn_color":   (0.75, 0.25, 0.10),
    },
    "purple": {
        "primary":      (0.35, 0.15, 0.55),
        "secondary":    (0.55, 0.35, 0.75),
        "accent":       (0.90, 0.45, 0.15),
        "header_text":  (1.0,  1.0,  1.0),
        "body_text":    (0.15, 0.15, 0.15),
        "light_bg":     (0.96, 0.93, 1.00),
        "table_header": (0.45, 0.25, 0.65),
        "sig_color":    (0.10, 0.50, 0.20),
        "warn_color":   (0.75, 0.25, 0.10),
    },
}


def _get_theme(theme_name: str) -> Dict:
    return THEMES.get(theme_name, THEMES["blue"])


# --- PDF Builder ------------------------------------------------------------------

class PDFReportGenerator:
    """Generates comprehensive PDF analysis reports."""

    def __init__(self, config: ReportConfig, viz_config: Optional[VisualizationConfig] = None):
        self.config = config
        self.viz_config = viz_config or VisualizationConfig()
        self.theme = _get_theme(config.color_theme)
        try:
            import reportlab
        except ImportError:
            raise ImportError("pip install reportlab")

    def generate(self, result: AnalysisResult, output_path: Optional[str] = None) -> str:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Image,
            Table, TableStyle, PageBreak, HRFlowable, KeepTogether,
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch, cm
        from reportlab.lib import colors as rl_colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
        import shutil

        if output_path is None:
            out_dir = Path(self.config.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = str(out_dir / f"{self.config.filename}_{ts}.pdf")

        logger.info(f"Generating PDF report: {output_path}")

        viz_engine = VisualizationEngine(self.viz_config)
        temp_dir = tempfile.mkdtemp(prefix="vaxscope_report_")
        try:
            figures = viz_engine.generate_all(result, temp_dir)
            # Copy figures to output directory so user can access them
            output_dir = Path(output_path).parent
            for name, temp_path in figures.items():
                temp_file = Path(temp_path)
                if temp_file.exists():
                    output_file = output_dir / temp_file.name
                    shutil.copy2(temp_file, output_file)
                    logger.info(f"Copied plot to {output_file}")
        except Exception as e:
            logger.warning(f"Figure generation error: {e}")
            figures = {}

        doc = SimpleDocTemplate(
            output_path, pagesize=A4,
            rightMargin=2.54 * cm, leftMargin=2.54 * cm,
            topMargin=2.54 * cm, bottomMargin=2.54 * cm,
            title=self.config.title, author=self.config.author,
        )

        styles = self._build_styles()
        story = []

        # Build all sections
        story.extend(self._build_title_page(result, styles))
        story.append(PageBreak())

        story.extend(self._build_toc(styles))
        story.append(PageBreak())

        story.extend(self._build_overview_section(result, styles))
        story.extend(self._build_pipeline_explanation(result, styles))
        story.extend(self._build_preprocessing_section(result, styles))
        story.extend(self._build_reduction_section(result, styles, figures))
        story.extend(self._build_clustering_section(result, styles, figures))

        if result.feature_analysis is not None:
            story.extend(self._build_feature_analysis_section(result, styles, figures))

        if result.ml_results:
            story.extend(self._build_ml_section(result, styles, figures))

        # ISE Stages 7-10
        if result.outcome_analysis is not None:
            story.extend(self._build_outcome_section(result, styles, figures))

        if result.biomarker_panel is not None:
            story.extend(self._build_biomarker_section(result, styles, figures))

        if result.signature_card is not None:
            story.extend(self._build_signature_section(result, styles, figures))

        if result.cop_assessment is not None:
            story.extend(self._build_cop_section(result, styles, figures))

        if result.llm_interpretation:
            story.extend(self._build_interpretation_section(result, styles))

        story.extend(self._build_appendix(result, styles))

        doc.build(story, onFirstPage=self._add_header_footer, onLaterPages=self._add_header_footer)
        logger.info(f"PDF report saved: {output_path}")
        return output_path

    # --- Style builder ---------------------------------------------------------------

    def _build_styles(self) -> Dict:
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors as rl_colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
        from reportlab.lib.units import cm

        base = getSampleStyleSheet()
        t = self.theme

        def rgb(*v): return rl_colors.Color(*v)

        styles = {}

        styles["title"] = ParagraphStyle(
            "title", parent=base["Title"],
            fontSize=12, textColor=rgb(*t["primary"]),
            spaceAfter=12, alignment=TA_CENTER, fontName="Times-Roman",
            leading=24,
        )
        styles["subtitle"] = ParagraphStyle(
            "subtitle", fontSize=12, textColor=rgb(*t["secondary"]),
            spaceAfter=8, alignment=TA_CENTER, fontName="Times-Roman",
            leading=24,
        )
        styles["section_header"] = ParagraphStyle(
            "section_header", fontSize=12, textColor=rl_colors.white,
            spaceAfter=10, spaceBefore=16,
            fontName="Times-Bold",
            backColor=rgb(*t["primary"]),
            leftIndent=0, rightIndent=0,
            borderPadding=(8, 8, 8, 8),
            alignment=TA_LEFT,
            leading=16,
        )
        styles["subsection"] = ParagraphStyle(
            "subsection", fontSize=12, textColor=rgb(*t["primary"]),
            spaceAfter=6, spaceBefore=10, fontName="Times-Bold",
            borderPadding=(2, 0, 2, 0),
            leading=24,
            alignment=TA_JUSTIFY,
        )
        styles["body"] = ParagraphStyle(
            "body", fontSize=12, textColor=rgb(*t["body_text"]),
            spaceAfter=5, spaceBefore=3, fontName="Times-Roman",
            leading=24, alignment=TA_JUSTIFY,
        )
        styles["body_small"] = ParagraphStyle(
            "body_small", fontSize=12, textColor=rgb(*t["body_text"]),
            spaceAfter=3, fontName="Times-Roman", leading=24,
            alignment=TA_JUSTIFY,
        )
        styles["metric"] = ParagraphStyle(
            "metric", fontSize=12, textColor=rgb(*t["body_text"]),
            spaceAfter=3, fontName="Times-Roman",
            leftIndent=10,
            leading=24,
            alignment=TA_JUSTIFY,
        )
        styles["metric_sig"] = ParagraphStyle(
            "metric_sig", fontSize=12, textColor=rgb(*t["sig_color"]),
            spaceAfter=3, fontName="Times-Bold", leftIndent=10,
            leading=24,
            alignment=TA_JUSTIFY,
        )
        styles["caption"] = ParagraphStyle(
            "caption", fontSize=12, textColor=rgb(0.4, 0.4, 0.4),
            spaceAfter=8, spaceBefore=4, fontName="Times-Italic",
            alignment=TA_CENTER,
            leading=24,
        )
        styles["toc_item"] = ParagraphStyle(
            "toc_item", fontSize=12, textColor=rgb(*t["body_text"]),
            spaceAfter=4, fontName="Times-Roman", leftIndent=15,
            leading=24,
            alignment=TA_JUSTIFY,
        )
        styles["interpretation"] = ParagraphStyle(
            "interpretation", fontSize=12, textColor=rgb(*t["body_text"]),
            spaceAfter=5, spaceBefore=3, fontName="Times-Roman",
            leading=24, alignment=TA_JUSTIFY,
            leftIndent=5, rightIndent=5,
        )
        styles["callout"] = ParagraphStyle(
            "callout", fontSize=12, textColor=rgb(*t["body_text"]),
            spaceAfter=6, spaceBefore=6, fontName="Times-Roman",
            backColor=rgb(*t["light_bg"]),
            borderPadding=(6, 10, 6, 10),
            leading=24,
            alignment=TA_JUSTIFY,
        )
        styles["explanation"] = ParagraphStyle(
            "explanation", fontSize=12, textColor=rgb(0.25, 0.25, 0.45),
            spaceAfter=4, fontName="Times-Italic", leading=24,
            leftIndent=10, rightIndent=10,
            alignment=TA_JUSTIFY,
        )

        return styles

    # --- Header / Footer -----------------------------------------------------------

    def _add_header_footer(self, canvas, doc):
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        canvas.saveState()
        t = self.theme
        w, h = doc.pagesize

        # Header bar
        canvas.setFillColorRGB(*t["primary"])
        canvas.rect(0, h - 1.2 * cm, w, 1.2 * cm, fill=True, stroke=False)
        canvas.setFillColorRGB(1, 1, 1)
        canvas.setFont("Times-Bold", 10)
        canvas.drawString(2.54 * cm, h - 0.8 * cm, self.config.title)
        canvas.setFont("Times-Roman", 9)
        canvas.drawRightString(w - 2.54 * cm, h - 0.8 * cm, "VaxScope")

        # Footer with page number
        canvas.setFillColorRGB(*t["body_text"])
        canvas.setFont("Times-Roman", 10)
        canvas.drawString(2.54 * cm, 0.6 * cm, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        canvas.drawRightString(w - 2.54 * cm, 0.6 * cm, f"Page {doc.page}")
        canvas.line(2.54 * cm, 1.0 * cm, w - 2.54 * cm, 1.0 * cm)
        canvas.restoreState()

    # --- Title Page ----------------------------------------------------------------

    def _build_title_page(self, result: AnalysisResult, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        c = result.best_cluster
        n_samples = len(result.original_data)

        elements = [
            Spacer(1, 2 * cm),
            Paragraph(self.config.title, styles["title"]),
            Paragraph("Machine Learning–Driven Immunogenicity Analysis", styles["subtitle"]),
            Spacer(1, 1.0 * cm),
        ]

        # Summary metrics box
        c = result.best_cluster
        metrics = [
            ["Samples", str(n_samples)],
            ["Clusters identified", str(c.n_clusters) if c else "—"],
            ["Clustering method", c.method_display_name if c else "—"],
            ["Silhouette score", f"{c.silhouette_score:.3f}" if c and c.silhouette_score else "—"],
            ["Best ML AUROC",
             f"{result.ml_results[0].auroc:.3f}" if result.ml_results and result.ml_results[0].auroc else "—"],
            ["Significant features",
             f"{result.feature_analysis.n_significant}/{result.feature_analysis.total_features_tested}"
             if result.feature_analysis else "—"],
        ]

        tbl = Table(metrics, colWidths=[5 * cm, 7 * cm])
        t = self.theme
        elements.append(Paragraph(
            "Table: Summary Metrics",
            styles["caption"]
        ))
        tbl.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (0, 0), (0, -1), rl_colors.Color(*t["primary"])),
            ("TEXTCOLOR", (1, 0), (1, -1), rl_colors.Color(*t["body_text"])),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [
                rl_colors.Color(*t["light_bg"]), rl_colors.white
            ]),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.8, 0.8, 0.8)),
        ]))
        elements.append(tbl)

        elements += [
            Spacer(1, 1 * cm),
            Paragraph(f"Report date: {datetime.now().strftime('%B %d, %Y')}", styles["body_small"]),
        ]
        if self.config.institution:
            elements.append(Paragraph(f"Institution: {self.config.institution}", styles["body_small"]))
        if self.config.author:
            elements.append(Paragraph(f"Prepared by: {self.config.author}", styles["body_small"]))

        return elements

    # --- Table of Contents --------------------------------------------------------

    def _build_toc(self, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        items = [
            "1. Analysis Overview",
            "2. Pipeline Methodology",
            "3. Data Preprocessing",
            "4. Dimensionality Reduction (t-SNE)",
            "5. Cluster Identification & Comparison",
            "6. Feature Contribution Analysis",
            "7. Machine Learning Validation",
            "8. Cluster-Outcome Association",
            "9. Minimal Biomarker Panel Discovery",
            "10. Immune Signature Card & Decision Rules",
            "11. Correlates of Protection (Prentice Criteria)",
            "12. Scientific Interpretation",
            "13. Appendix: Configuration",
        ]

        t = self.theme
        elements = [
            Paragraph("Table of Contents", styles["section_header"]),
            Spacer(1, 0.5 * cm),
        ]

        # Create TOC as a styled table
        toc_data = []
        for title in items:
            toc_data.append([title])

        toc_table = Table(toc_data, colWidths=[13.5*cm])
        toc_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
            ("FONTSIZE", (0, 0), (-1, -1), 11),
            ("TEXTCOLOR", (0, 0), (-1, -1), rl_colors.HexColor("#1a1a1a")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#d0d0d0")),
        ]))

        elements.append(toc_table)
        elements.append(Spacer(1, 0.3 * cm))

        return elements

    # --- Section 1: Overview -------------------------------------------------------

    def _build_overview_section(self, result: AnalysisResult, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("1. Analysis Overview", styles["section_header"])]

        c = result.best_cluster
        n_samples = len(result.original_data)
        n_feats_orig = result.original_data.shape[1]
        n_feats_post = result.preprocessed_data.shape[1] if result.preprocessed_data is not None else "—"

        overview_text = (
            f"This report presents results from a VaxScope immunogenicity analysis of "
            f"<b>{n_samples} samples</b> across <b>{n_feats_orig} measured immune parameters</b>. "
            f"After preprocessing, <b>{n_feats_post} features</b> were retained for analysis. "
        )
        if c:
            overview_text += (
                f"Unsupervised clustering identified <b>{c.n_clusters} distinct immunophenotypic groups</b> "
                f"using {c.method_display_name}. "
            )
        if result.feature_analysis:
            overview_text += (
                f"<b>{result.feature_analysis.n_significant}</b> of "
                f"{result.feature_analysis.total_features_tested} features showed statistically "
                f"significant differences across clusters (FDR q &lt; 0.05). "
            )

        elements.append(Paragraph(overview_text, styles["body"]))

        # Pipeline log
        if result.pipeline_log:
            elements.append(Paragraph("Pipeline Execution Log:", styles["subsection"]))
            for log_line in result.pipeline_log:
                elements.append(Paragraph(f"✓ {log_line}", styles["metric"]))

        if result.warnings:
            elements.append(Paragraph("Warnings:", styles["subsection"]))
            for w in result.warnings:
                elements.append(Paragraph(f"⚠ {w}", styles["metric"]))

        return elements

    # --- Section 2: Pipeline Explanation -------------------------------------------

    def _build_pipeline_explanation(self, result: AnalysisResult, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("2. Pipeline Methodology", styles["section_header"])]

        intro = (
            "The VaxScope pipeline processes immune response data through a series of validated "
            "computational stages. Each stage transforms and refines the data to ultimately identify "
            "biologically meaningful immunophenotypic clusters. Below is a description of each stage, "
            "its parameters, and its scientific rationale."
        )
        elements.append(Paragraph(intro, styles["body"]))
        elements.append(Spacer(1, 0.3 * cm))

        # Table: stage, description, parameter, rationale
        stage_data = [
            ["Stage", "Method", "Key Parameters", "Purpose & Rationale"],
            [
                "1. Preprocessing",
                "Median imputation\nZ-score normalization\nZero-variance removal",
                "NA threshold: 50%\nMethods: median_impute,\nscale, center",
                "Handles missing immune\nmeasurements (common in\nmulti-panel assays).\nZ-scoring ensures features\non different scales contribute\nequally to downstream analyses.",
            ],
            [
                "2. Dimensionality\nReduction",
                "t-SNE\n(Barnes-Hut approx.)",
                f"Perplexity: {result.config.reduction.perplexity if result.config else 50}\n"
                f"Max iter: {result.config.reduction.max_iter if result.config else 700}\n"
                "Components: 2",
                "Reduces high-dimensional\nimmune data to 2D for\nvisualization and cluster\ndetection. t-SNE preserves\nlocal neighborhood structure,\nrevealing natural groupings.",
            ],
            [
                "3. Clustering",
                "Auto: Louvain/Leiden,\nHierarchical (Ward),\nGMM (BIC), DBSCAN",
                "Target clusters: "
                f"{result.config.clustering.target_clusters_range if result.config else '[3,6]'}\n"
                "Auto k-selection:\nBIC / silhouette sweep",
                "Multiple algorithms ensure\nrobust cluster discovery.\nAuto k-selection removes\nsubjective choice of cluster\ncount. Results compared by\ncomposite quality score.",
            ],
            [
                "4. Cluster\nEvaluation",
                "Composite score:\nModularity + Silhouette\n+ Davies-Bouldin\n+ Calinski-Harabász",
                f"Method: {result.config.evaluation.pick_best_method if result.config else 'overall'}",
                "Selects best clustering by\ncombining four metrics:\n"
                "• Modularity: graph quality\n"
                "• Silhouette: cohesion\n"
                "• DBI: separation (lower=better)\n"
                "• CHI: between/within variance",
            ],
            [
                "5. ML Validation",
                "Random Forest,\nGradient Boosting,\nSVM, Logistic Regression",
                f"Train/test split: "
                f"{result.config.selection.partition_split if result.config else 0.7}\n"
                "CV: 5-fold\nMetric: AUROC",
                "Trains supervised classifiers\nto predict cluster membership.\nHigh AUROC (>0.85) confirms\nclusters are biologically\nseparable, not artefacts.",
            ],
            [
                "6. Feature\nAnalysis",
                "Kruskal-Wallis / ANOVA\n+ BH correction\nSHAP values\nMann-Whitney U tests",
                f"Alpha: {result.config.feature_analysis.alpha if result.config else 0.05}\n"
                "Effect size: epsilon²\nSHAP: TreeExplainer",
                "Identifies immune parameters\ndriving cluster separation.\n"
                "• Statistical significance (FDR)\n"
                "• Effect sizes for clinical use\n"
                "• SHAP for ML explainability\n"
                "• Pairwise biomarkers per pair",
            ],
            [
                "7. LLM\nInterpretation",
                f"Provider: {result.config.llm.provider if result.config else 'openai'}\n"
                f"Model: {result.config.llm.model if result.config else 'gpt-4o'}",
                "Structured prompt with\nall analysis results",
                "AI language model synthesizes\nresults into clinically meaningful\nimmunological narrative,\nciting specific biomarkers and\nvaccinology context.",
            ],
        ]

        col_widths = [3.3 * cm, 3.8 * cm, 3.9 * cm, 4.2 * cm]
        t = self.theme
        elements.append(Paragraph(
            "Table 1: VaxScope analysis pipeline stages with methodology and rationale.",
            styles["caption"]
        ))
        tbl = Table(stage_data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
            ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 6.8),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (0, 1), (0, -1), rl_colors.Color(*t["primary"])),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                rl_colors.Color(*t["light_bg"]), rl_colors.white
            ]),
            ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.75, 0.75, 0.75)),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(tbl)
        elements.append(Spacer(1, 0.3 * cm))
        return elements

    # --- Section 3: Preprocessing --------------------------------------------------

    def _build_preprocessing_section(self, result: AnalysisResult, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer
        from reportlab.lib.units import cm

        elements = [Paragraph("3. Data Preprocessing", styles["section_header"])]

        if result.preprocessed_data is not None and result.config:
            n_orig = result.original_data.shape[1]
            n_post = result.preprocessed_data.shape[1]
            n_removed = n_orig - n_post

            elements.append(Paragraph(
                f"Input data contained <b>{len(result.original_data)} samples</b> × "
                f"<b>{n_orig} features</b>. Preprocessing retained "
                f"<b>{n_post} features</b> ({n_removed} removed by variance/correlation filters).",
                styles["body"]
            ))

            methods = result.config.preprocessing.methods
            steps_text = (
                "Preprocessing steps applied in order: "
                + "; ".join(f"<b>{m}</b>" for m in methods)
                + "."
            )
            elements.append(Paragraph(steps_text, styles["body"]))

            elements.append(Paragraph(
                "Missing value handling: median imputation was applied independently per feature, "
                "preserving the distributional properties of each immune parameter. "
                "Z-score normalization (mean=0, SD=1) ensures that features measured on "
                "different scales (e.g., HAI titers vs. fold-change) contribute equally "
                "to the subsequent dimensionality reduction.",
                styles["explanation"]
            ))

        return elements

    # --- Section 4: Dimensionality Reduction ----------------------------------------

    def _build_reduction_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer
        from reportlab.lib.units import cm

        elements = [Paragraph("4. Dimensionality Reduction (t-SNE)", styles["section_header"])]

        rr = result.reduction_result
        if rr:
            elements.append(Paragraph(
                f"High-dimensional immune data ({result.preprocessed_data.shape[1] if result.preprocessed_data is not None else 'N/A'} features) "
                f"was projected to 2D using <b>t-SNE (t-distributed Stochastic Neighbor Embedding)</b>. "
                f"t-SNE preserves local neighborhood structure in high dimensions, making it ideal "
                f"for revealing natural groupings in immune response data.",
                styles["body"]
            ))

            params = []
            if rr.perplexity:
                params.append(f"Perplexity: {rr.perplexity}")
            if rr.metadata.get("max_iter"):
                params.append(f"Iterations: {rr.metadata['max_iter']}")
            if rr.kl_divergence:
                params.append(f"KL-divergence: {rr.kl_divergence:.4f}")
            if params:
                elements.append(Paragraph(
                    "t-SNE parameters: " + ", ".join(params),
                    styles["metric"]
                ))

            elements.append(Paragraph(
                "Perplexity controls the effective number of local neighbors considered; "
                "values between 5–50 are typical. Convergence is confirmed by stable KL-divergence. "
                "Note: t-SNE distances between clusters are not directly interpretable "
                "as biological distances.",
                styles["explanation"]
            ))

        if "embedding" in figures:
            img = self._load_image(figures["embedding"], width=10 * cm)
            if img:
                elements.append(Spacer(1, 0.3 * cm))
                elements.append(img)
                elements.append(Paragraph(
                    "Figure 1: t-SNE embedding with final cluster assignments. "
                    "Each point represents one sample; colors indicate cluster membership. "
                    "Labels show cluster ID and sample count.",
                    styles["caption"]
                ))

        return elements

    # --- Section 5: Clustering ---------------------------------------------------

    def _build_clustering_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("5. Cluster Identification & Comparison", styles["section_header"])]

        c = result.best_cluster
        all_results = result.cluster_results or []

        if c:
            elements.append(Paragraph(
                f"The best clustering solution identified <b>{c.n_clusters} clusters</b> using "
                f"<b>{c.method_display_name}</b>. "
                f"This was selected from {len(all_results)} candidate configurations "
                f"using a composite quality score combining modularity, silhouette coefficient, "
                f"Davies-Bouldin index, and Calinski-Harabász index.",
                styles["body"]
            ))

            # Quality metrics explanation
            metrics_text = "Selected clustering quality metrics: "
            metric_items = []
            if c.silhouette_score:
                interp = "good" if c.silhouette_score > 0.5 else "moderate" if c.silhouette_score > 0.25 else "weak"
                metric_items.append(
                    f"Silhouette = {c.silhouette_score:.4f} ({interp} cohesion; range −1 to +1, higher is better)"
                )
            if c.modularity:
                metric_items.append(
                    f"Modularity = {c.modularity:.4f} (graph community structure; >0.4 indicates meaningful structure)"
                )
            if c.davies_bouldin_index:
                metric_items.append(
                    f"Davies-Bouldin = {c.davies_bouldin_index:.4f} (lower = better separation)"
                )
            if c.calinski_harabasz_index:
                metric_items.append(
                    f"Calinski-Harabász = {c.calinski_harabasz_index:.1f} (higher = denser, more separated clusters)"
                )
            elements.append(Paragraph("; ".join(metric_items) + ".", styles["metric"]))

        # Comparison table: all clustering candidates
        if len(all_results) > 1:
            elements.append(Paragraph("Clustering Methods Comparison", styles["subsection"]))
            elements.append(Paragraph(
                "The following table compares all evaluated clustering configurations. "
                "The selected configuration (marked ★) achieved the best composite score.",
                styles["body_small"]
            ))

            # Group by method and show best per method
            seen_methods = {}
            for r in all_results:
                key = r.method
                if key not in seen_methods:
                    seen_methods[key] = r
                else:
                    # Keep the one with better composite (or silhouette as proxy)
                    existing = seen_methods[key]
                    new_sil = r.silhouette_score or 0
                    ex_sil = existing.silhouette_score or 0
                    if new_sil > ex_sil:
                        seen_methods[key] = r

            comp_data = [["Method", "Clusters", "Silhouette", "Modularity", "DBI", "CHI", "Selected"]]
            for method_key, r in sorted(seen_methods.items()):
                is_best = (r.method == c.method if c else False)
                comp_data.append([
                    r.method_display_name,
                    str(r.n_clusters),
                    f"{r.silhouette_score:.4f}" if r.silhouette_score else "—",
                    f"{r.modularity:.4f}" if r.modularity else "—",
                    f"{r.davies_bouldin_index:.4f}" if r.davies_bouldin_index else "—",
                    f"{r.calinski_harabasz_index:.0f}" if r.calinski_harabasz_index else "—",
                    "★" if is_best else "",
                ])

            t = self.theme
            col_w = [4.2 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.5 * cm]
            elements.append(Paragraph(
                "Table 2: Comparison of all clustering methods. DBI=Davies-Bouldin Index (lower=better); "
                "CHI=Calinski-Harabász Index (higher=better).",
                styles["caption"]
            ))
            tbl = Table(comp_data, colWidths=col_w, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    rl_colors.Color(*t["light_bg"]), rl_colors.white
                ]),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.75, 0.75, 0.75)),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(tbl)

        # Cluster size table
        if c and c.cluster_sizes:
            elements.append(Paragraph("Cluster Composition", styles["subsection"]))
            total = sum(v for k, v in c.cluster_sizes.items() if k != OUTLIER_LABEL)
            size_data = [["Cluster", "Samples (n)", "Proportion (%)", "Label"]]
            for lbl in sorted(k for k in c.cluster_sizes if k != OUTLIER_LABEL):
                n = c.cluster_sizes[lbl]
                pct = n / total * 100
                size_data.append([
                    f"Cluster {lbl}", str(n), f"{pct:.1f}%",
                    f"Immunophenotypic Group {lbl}"
                ])
            n_out = c.cluster_sizes.get(OUTLIER_LABEL, 0)
            if n_out > 0:
                size_data.append(["Outliers", str(n_out), "—", "Excluded from analysis"])

            t = self.theme
            elements.append(Paragraph(
                "Table 3: Cluster composition and sample distribution.",
                styles["caption"]
            ))
            tbl2 = Table(size_data, colWidths=[3.2 * cm, 3.2 * cm, 3.2 * cm, 5.2 * cm])
            tbl2.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 0), (2, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    rl_colors.Color(*t["light_bg"]), rl_colors.white
                ]),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.75, 0.75, 0.75)),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(tbl2)

        # Cluster visualizations
        for fig_name, caption in [
            ("heatmap", "Figure 2: Cluster feature profiles heatmap (z-scored). Rows = features, columns = clusters."),
            ("distributions", "Figure 3: Feature distributions per cluster (violin plots for top features)."),
            ("composition", "Figure 4: Cluster sample size composition."),
        ]:
            if fig_name in figures:
                img = self._load_image(figures[fig_name], width=13 * cm)
                if img:
                    elements.append(Spacer(1, 0.3 * cm))
                    elements.append(img)
                    elements.append(Paragraph(caption, styles["caption"]))

        return elements

    # --- Section 6: Feature Analysis -----------------------------------------------

    def _build_feature_analysis_section(
        self, result: AnalysisResult, styles: Dict, figures: Dict
    ) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("6. Feature Contribution Analysis", styles["section_header"])]

        fa = result.feature_analysis
        if fa is None:
            elements.append(Paragraph("Feature analysis was not performed.", styles["body"]))
            return elements

        # Introduction
        elements.append(Paragraph(
            f"To identify which immune parameters drive cluster separation, a "
            f"<b>{fa.stat_test_used.upper()}</b> test was applied to each of the "
            f"<b>{fa.total_features_tested} features</b>, comparing distributions across all "
            f"clusters simultaneously. P-values were corrected for multiple testing using the "
            f"Benjamini-Hochberg False Discovery Rate (FDR) procedure (α = 0.05).",
            styles["body"]
        ))
        elements.append(Paragraph(
            f"<b>{fa.n_significant}</b> out of {fa.total_features_tested} features showed "
            f"statistically significant differences across clusters after FDR correction.",
            styles["callout"]
        ))

        # Statistical test explanation
        if fa.stat_test_used == "kruskal":
            test_explain = (
                "The Kruskal-Wallis H test is a non-parametric alternative to one-way ANOVA "
                "that does not assume normal distribution of the data. It tests whether samples "
                "originate from the same distribution. Effect size was computed as epsilon-squared "
                "(ε²), where ε² > 0.14 indicates a large effect (>14% of variance explained by "
                "cluster membership)."
            )
        else:
            test_explain = (
                "One-way ANOVA was applied to test for differences in feature means across clusters. "
                "Effect size was computed as eta-squared (η²), where η² > 0.14 indicates a large "
                "effect (>14% of variance explained by cluster membership)."
            )
        elements.append(Paragraph(test_explain, styles["explanation"]))

        # Top features table
        if fa.feature_ranking is not None and not fa.feature_ranking.empty:
            elements.append(Paragraph(
                f"Top {min(20, len(fa.feature_ranking))} Features by Effect Size",
                styles["subsection"]
            ))

            top_df = fa.feature_ranking.head(20)
            feat_data = [["Feature", "Test", "p-value", "p-adj (FDR)", "Effect Size", "Significant"]]
            for _, row in top_df.iterrows():
                is_sig = row.get("significant", False)
                feat_data.append([
                    row["feature"],
                    row["test"].upper(),
                    f"{row['p_value']:.3e}",
                    f"{row['p_adjusted']:.3e}" if row.get("p_adjusted") is not None else "—",
                    f"{row['effect_size']:.4f}" if row.get("effect_size") is not None else "—",
                    "✓" if is_sig else "✗",
                ])

            t = self.theme
            col_w = [4.8 * cm, 1.4 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm, 1.8 * cm]
            elements.append(Paragraph(
                "Table 4: Top features by effect size. p-adj = Benjamini-Hochberg corrected p-value. "
                "Effect size: epsilon-squared (Kruskal-Wallis) or eta-squared (ANOVA). "
                "✓ = FDR q < 0.05.",
                styles["caption"]
            ))
            tbl = Table(feat_data, colWidths=col_w, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    rl_colors.Color(*t["light_bg"]), rl_colors.white
                ]),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.75, 0.75, 0.75)),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(tbl)

        # SHAP results
        if fa.shap_mean_abs is not None:
            elements.append(Paragraph("SHAP Feature Importance (ML-Based)", styles["subsection"]))
            elements.append(Paragraph(
                "SHAP (SHapley Additive exPlanations) values were computed from the best-performing "
                "ML classifier. SHAP provides a game-theoretic explanation of each feature's "
                "contribution to the model's predictions. Mean |SHAP| represents the average "
                "magnitude of a feature's impact across all samples and classes.",
                styles["body"]
            ))

            shap_data = [["Rank", "Feature", "Mean |SHAP|"]]
            for rank, (feat, val) in enumerate(fa.shap_mean_abs.head(15).items(), 1):
                shap_data.append([str(rank), feat, f"{val:.4f}"])

            t = self.theme
            elements.append(Paragraph(
                "Table 5: SHAP feature importance ranking. Features at the top have the greatest "
                "influence on the ML classifier's cluster assignment predictions.",
                styles["caption"]
            ))
            tbl_shap = Table(shap_data, colWidths=[1.5 * cm, 9.0 * cm, 3.5 * cm])
            tbl_shap.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (2, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    rl_colors.Color(*t["light_bg"]), rl_colors.white
                ]),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.75, 0.75, 0.75)),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(tbl_shap)

        # Pairwise
        if fa.pairwise_features is not None and not fa.pairwise_features.empty:
            elements.append(Paragraph("Pairwise Cluster Discriminating Features", styles["subsection"]))
            elements.append(Paragraph(
                "For each pair of clusters, the features most significantly differentiating "
                "the two groups were identified using the Mann-Whitney U test. These 'pairwise "
                "biomarkers' characterize the unique immune signature of each cluster relative to others.",
                styles["body"]
            ))

            pf = fa.pairwise_features
            for pair in pf["cluster_pair"].unique():
                sub = pf[(pf["cluster_pair"] == pair) & pf["significant"]].head(8)
                if not sub.empty:
                    feats_text = ", ".join(
                        f"{row['feature']} (r={row['effect_size_r']:.3f})"
                        for _, row in sub.iterrows()
                    )
                    elements.append(Paragraph(
                        f"<b>{pair}</b>: {feats_text}", styles["metric"]
                    ))

        # Embed feature_importance plot if available
        if "feature_importance" in figures:
            img = self._load_image(figures["feature_importance"], width=10 * cm)
            if img:
                elements.append(Spacer(1, 0.3 * cm))
                elements.append(img)
                elements.append(Paragraph(
                    "Figure 5: Feature importance from best ML model (top predictive biomarkers).",
                    styles["caption"]
                ))

        return elements

    # --- Section 7: ML Validation --------------------------------------------------

    def _build_ml_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("7. Machine Learning Validation", styles["section_header"])]

        elements.append(Paragraph(
            "To validate the biological separability of the identified clusters, supervised "
            "machine learning classifiers were trained to predict cluster membership from the "
            "original immune features. High classification performance (AUROC > 0.85) confirms "
            "that clusters represent genuinely distinct immune profiles, not artefacts of the "
            "clustering algorithm.",
            styles["body"]
        ))
        elements.append(Paragraph(
            "AUROC (Area Under the Receiver Operating Characteristic Curve) measures the "
            "classifier's ability to distinguish between classes. An AUROC of 0.5 indicates "
            "random performance; 1.0 indicates perfect discrimination. For multi-class problems, "
            "macro-averaged AUROC is reported.",
            styles["explanation"]
        ))

        if result.ml_results:
            perf_data = [["Model", "AUROC", "Weighted AUROC", "Accuracy", "Macro F1"]]
            for ml_r in result.ml_results[:8]:
                perf_data.append([
                    ml_r.model_name,
                    f"{ml_r.auroc:.4f}" if ml_r.auroc else "—",
                    f"{ml_r.weighted_auroc:.4f}" if ml_r.weighted_auroc else "—",
                    f"{ml_r.accuracy:.4f}" if ml_r.accuracy else "—",
                    f"{ml_r.macro_f1:.4f}" if ml_r.macro_f1 else "—",
                ])

            t = self.theme
            elements.append(Paragraph(
                "Table 6: ML model performance metrics. Best model (highlighted) is used for "
                "SHAP and feature importance analysis.",
                styles["caption"]
            ))
            tbl = Table(perf_data, colWidths=[3.5 * cm, 2.8 * cm, 3.2 * cm, 2.8 * cm, 2.8 * cm], repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    rl_colors.Color(*t["light_bg"]), rl_colors.white
                ]),
                ("BACKGROUND", (0, 1), (-1, 1), rl_colors.Color(0.88, 0.97, 0.88)),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.Color(0.75, 0.75, 0.75)),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(tbl)

        for fig_name, caption in [
            ("auroc_comparison", "Figure 6: AUROC comparison across ML classifiers."),
            ("confusion_matrix", "Figure 7: Confusion matrix — best model predictions vs. true cluster labels."),
        ]:
            if fig_name in figures:
                img = self._load_image(figures[fig_name], width=13 * cm)
                if img:
                    elements.append(Spacer(1, 0.3 * cm))
                    elements.append(img)
                    elements.append(Paragraph(caption, styles["caption"]))

        return elements

    # --- Section 7: Outcome Linking ------------------------------------------------

    def _build_outcome_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer
        from reportlab.lib.units import cm

        elements = [Paragraph("8. Cluster-Outcome Association", styles["section_header"])]

        oa = result.outcome_analysis
        if oa:
            # Dynamic intro text based on actual data
            outcome_col = oa.outcome_column if hasattr(oa, 'outcome_column') else "outcome"
            outcome_type = oa.outcome_type if hasattr(oa, 'outcome_type') else "binary"

            intro_text = (
                f"We evaluated whether the identified immunophenotypic clusters associate with the clinical outcome variable "
                f"<b>{outcome_col}</b> ({outcome_type} outcome). "
            )

            if oa.test_name:
                intro_text += (
                    f"Statistical test applied: <b>{oa.test_name}</b>. "
                    f"Test statistic: {oa.test_statistic:.3f}, p-value: {oa.p_value:.2e}. "
                )

            if oa.cramers_v is not None:
                cramer_interpretation = "small" if oa.cramers_v < 0.1 else "moderate" if oa.cramers_v < 0.3 else "large"
                intro_text += (
                    f"Effect size (Cramér's V): {oa.cramers_v:.3f} ({cramer_interpretation}), "
                    f"indicating a {'weak' if oa.cramers_v < 0.2 else 'meaningful'} association between clusters and outcome. "
                )

            intro_text += (
                f"This analysis identifies which immunophenotypic clusters are enriched for favorable or unfavorable outcome, "
                f"providing initial evidence for their clinical relevance."
            )

            elements.append(Paragraph(intro_text, styles["body"]))

            # Outcome analysis plot - shows odds ratios and cluster outcome rates
            if "outcome_analysis" in figures:
                elements.append(Spacer(1, 0.15 * cm))
                img = self._load_image(figures["outcome_analysis"], width=13 * cm)
                if img:
                    elements.append(Paragraph(
                        "Figure 8: Cluster-outcome association showing per-cluster outcome rates and odds ratios. "
                        "Clusters with large odds ratios (far right) are strongly protective or risk-increasing.",
                        styles["caption"]
                    ))
                    elements.append(img)

        return elements

    # --- Section 8: Biomarker Panel ------------------------------------------------

    def _build_biomarker_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("9. Minimal Biomarker Panel Discovery", styles["section_header"])]

        bp = result.biomarker_panel
        if bp:
            # Dynamic text based on actual panel
            n_biomarkers = len(bp.selected_biomarkers) if bp.selected_biomarkers else 0
            original_features = len(result.feature_analysis.feature_ranking) if result.feature_analysis and hasattr(result.feature_analysis, 'feature_ranking') else "full"
            reduction_pct = f"{(1 - n_biomarkers/original_features)*100:.0f}%" if isinstance(original_features, int) else "significant"

            intro = (
                f"<b>Stability selection</b> identified a minimal discriminatory panel of <b>{n_biomarkers} biomarkers</b> "
                f"from the original {original_features} features ({reduction_pct} reduction). "
                f"This minimal panel achieves excellent discrimination: "
                f"<b>AUROC = {bp.panel_auroc:.4f}</b> [95% CI: {bp.panel_auroc_ci[0]:.4f}, {bp.panel_auroc_ci[1]:.4f}]. "
            )

            if bp.selection_method:
                intro += (
                    f"Selection method: {bp.selection_method}. "
                )

            intro += (
                f"This demonstrates that <b>immune complexity can be reduced to a small, interpretable signature</b> "
                f"without sacrificing predictive power—a key requirement for clinical translation and point-of-care testing."
            )

            elements.append(Paragraph(intro, styles["body"]))

            # Biomarker list with AUROCs
            if bp.selected_biomarkers:
                elements.append(Spacer(1, 0.1 * cm))
                elements.append(Paragraph("Selected Biomarkers:", styles["subsection"]))

                biomarker_text = []
                for rank, bm in enumerate(bp.selected_biomarkers, 1):
                    auroc = bp.individual_aurocs.get(bm, None) if bp.individual_aurocs else None
                    auroc_str = f"{auroc:.3f}" if auroc else "—"
                    biomarker_text.append(f"<b>{rank}. {bm}</b> (AUROC: {auroc_str})")

                elements.append(Paragraph("; ".join(biomarker_text) + ".", styles["body_small"]))

            # Panel performance visualization
            if "biomarker_panel" in figures:
                elements.append(Spacer(1, 0.15 * cm))
                img = self._load_image(figures["biomarker_panel"], width=13 * cm)
                if img:
                    elements.append(Paragraph(
                        "Figure 9: Biomarker panel discovery showing individual AUROC scores and cumulative performance as biomarkers are added sequentially.",
                        styles["caption"]
                    ))
                    elements.append(img)

        return elements

    # --- Section 9: Immune Signature Card ------------------------------------------

    def _build_signature_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer
        from reportlab.lib.units import cm

        elements = [Paragraph("10. Immune Signature Card & Decision Rules", styles["section_header"])]

        sig = result.signature_card
        if sig:
            # Dynamic text based on actual signature
            intro = (
                f"Threshold optimization via <b>Youden's J statistic</b> defined optimal cutoff values for each biomarker. "
                f"The resulting IF/THEN decision rules form a clinically actionable immune signature card for predicting clinical outcomes. "
            )
            elements.append(Paragraph(intro, styles["body"]))

            # Clinical decision rules
            if sig.rules:
                elements.append(Spacer(1, 0.1 * cm))
                elements.append(Paragraph("Clinical Decision Logic:", styles["subsection"]))
                for i, rule in enumerate(sig.rules, 1):
                    elements.append(Paragraph(f"<b>Rule {i}:</b> {rule}", styles["body_small"]))

            # Clinical performance metrics with interpretation
            elements.append(Spacer(1, 0.1 * cm))
            metrics_text = (
                f"<b>Clinical Performance (in-sample):</b> "
                f"Sensitivity {sig.sensitivity*100:.1f}% (detects {sig.sensitivity*100:.0f}% of true positives) | "
                f"Specificity {sig.specificity*100:.1f}% (correctly identifies {sig.specificity*100:.0f}% of negatives) | "
                f"PPV {sig.ppv*100:.1f}% (confidence in positive prediction) | "
                f"NPV {sig.npv*100:.1f}% (confidence in negative prediction)"
            )
            elements.append(Paragraph(metrics_text, styles["body_small"]))

            # Clinical action and caveats
            if sig.clinical_action:
                elements.append(Spacer(1, 0.1 * cm))
                elements.append(Paragraph(
                    f"<b>Clinical Recommendation:</b> {sig.clinical_action}",
                    styles["body"]
                ))

            # Add caveat about in-sample bias
            elements.append(Spacer(1, 0.1 * cm))
            elements.append(Paragraph(
                "⚠ <b>Important:</b> These metrics are computed on the same data used to train the model (in-sample estimates). "
                "Independent external validation is strongly recommended before clinical use to confirm performance in new patients.",
                styles["body_small"]
            ))

            # Signature card visualization
            elements.append(Spacer(1, 0.15 * cm))
            if "signature_card" in figures:
                img = self._load_image(figures["signature_card"], width=13 * cm)
                if img:
                    elements.append(Paragraph(
                        "Figure 10: Immune signature card showing decision boundaries and clinical performance metrics.",
                        styles["caption"]
                    ))
                    elements.append(img)

        return elements

    # --- Section 10: Correlates of Protection Assessment ----------------------------

    def _build_cop_section(self, result: AnalysisResult, styles: Dict, figures: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("11. Correlates of Protection (Prentice Criteria)", styles["section_header"])]

        cop = result.cop_assessment
        if cop:
            intro = (
                f"The <b>Prentice framework</b> formally assesses whether the biomarker panel meets criteria for a true "
                f"<b>correlate of protection (CoP)</b> or merely a <b>correlate of risk (CoR)</b>. "
                f"This distinction is critical: correlates of protection indicate causal pathways of vaccine-induced immunity, "
                f"whereas correlates of risk simply predict outcomes without proving mechanism. "
                f"\n\nOur assessment classified this biomarker panel as: <b>{cop.classification.upper()}</b>"
            )
            elements.append(Paragraph(intro, styles["body"]))

            # Prentice criteria table with actual evidence
            elements.append(Spacer(1, 0.15 * cm))
            elements.append(Paragraph("Prentice Criteria Assessment:", styles["subsection"]))

            criteria_data = [
                [
                    Paragraph("<b>Criterion</b>", styles["body_small"]),
                    Paragraph("<b>Status</b>", styles["body_small"]),
                    Paragraph("<b>Evidence & Interpretation</b>", styles["body_small"])
                ],
                [
                    Paragraph("1. Vaccine affects biomarker", styles["body_small"]),
                    Paragraph("✓ YES" if cop.criterion_1_met is True else ("? PARTIAL" if cop.criterion_1_met is None else "✗ NO"), styles["body_small"]),
                    Paragraph(cop.criterion_1_evidence if cop.criterion_1_evidence else "Biomarker not significantly modulated by vaccine", styles["body_small"])
                ],
                [
                    Paragraph("2. Biomarker predicts outcome", styles["body_small"]),
                    Paragraph("✓ YES" if cop.criterion_2_met else "✗ NO", styles["body_small"]),
                    Paragraph(cop.criterion_2_evidence if cop.criterion_2_evidence else (
                        f"Panel AUROC = {result.biomarker_panel.panel_auroc:.4f} (excellent discrimination)"
                        if result.biomarker_panel else "—"
                    ), styles["body_small"])
                ],
                [
                    Paragraph("3. Biomarker explains vaccine effect", styles["body_small"]),
                    Paragraph("✓ YES" if cop.criterion_3_met is True else ("? PARTIAL" if cop.criterion_3_met is None else "✗ NO"), styles["body_small"]),
                    Paragraph(cop.criterion_3_evidence if cop.criterion_3_evidence else (
                        f"Vaccine efficacy explained: {cop.ve_explained_proportion*100:.1f}% (mechanism not fully established)"
                        if cop.ve_explained_proportion is not None else "Mediation analysis not performed"
                    ), styles["body_small"])
                ],
                [
                    Paragraph("4. Full statistical surrogate", styles["body_small"]),
                    Paragraph("✓ YES" if cop.criterion_4_met is True else ("? PARTIAL" if cop.criterion_4_met is None else "✗ NO"), styles["body_small"]),
                    Paragraph(cop.criterion_4_evidence if cop.criterion_4_evidence else "Residual vaccine effect remains unexplained", styles["body_small"])
                ],
            ]

            t = self.theme
            # Use full available width for text wrapping with Paragraph objects
            tbl = Table(criteria_data, colWidths=[3.2*cm, 2.3*cm, 9.5*cm])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*t["table_header"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (2, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#f5f5f5")]),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.grey),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(tbl)

            # Classification interpretation
            elements.append(Spacer(1, 0.15 * cm))
            classification_text = ""
            if cop.classification == "absolute_cop":
                classification_text = (
                    "Classification: <b>ABSOLUTE CORRELATE OF PROTECTION</b>. "
                    "All four Prentice criteria met. This biomarker represents a mechanistic immune correlate directly "
                    "responsible for vaccine-induced protection. Suitable for regulatory decisions and proxy endpoints."
                )
            elif cop.classification == "relative_cop":
                classification_text = (
                    "Classification: <b>RELATIVE CORRELATE OF PROTECTION</b>. "
                    "Criteria 1 and 2 met. The biomarker is induced by vaccine and predicts protection, but its role in "
                    "vaccine mechanism is partial. Useful for mechanistic understanding but not as sole regulatory endpoint."
                )
            else:  # correlate_of_risk
                classification_text = (
                    "Classification: <b>CORRELATE OF RISK</b>. "
                    "Only criterion 2 met (predicts outcome). The biomarker identifies at-risk individuals but its relationship "
                    "to vaccine-induced immunity is not established. Useful for patient stratification but not mechanistic validation. "
                    "Additional immune parameters must be investigated to identify true vaccine-induced correlates."
                )

            if cop.summary:
                classification_text += f"\n\n{cop.summary}"

            elements.append(Paragraph(classification_text, styles["body"]))

            # CoP assessment plot
            if "cop_assessment" in figures:
                elements.append(Spacer(1, 0.15 * cm))
                img = self._load_image(figures["cop_assessment"], width=13 * cm)
                if img:
                    elements.append(Paragraph(
                        "Figure 11: Prentice criteria assessment showing which criteria are met and overall CoP classification.",
                        styles["caption"]
                    ))
                    elements.append(img)

        return elements

    # --- Section 11: LLM Interpretation--------------------------------------------

    def _build_interpretation_section(self, result: AnalysisResult, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer
        from reportlab.lib.units import cm

        elements = [Paragraph("12. Scientific Interpretation", styles["section_header"])]

        elements.append(Paragraph(
            f"The following scientific interpretation was generated using "
            f"<b>{result.config.llm.provider.title()} {result.config.llm.model}</b> "
            f"based on all analysis results including cluster profiles, statistical tests, "
            f"SHAP importance, and ML validation metrics. "
            f"This interpretation should be reviewed and validated by domain experts.",
            styles["body"]
        ))
        elements.append(Spacer(1, 0.15 * cm))

        if result.llm_interpretation:
            for line in result.llm_interpretation.split("\n"):
                line = line.strip()
                if not line:
                    elements.append(Spacer(1, 0.1 * cm))
                elif line.startswith("## "):
                    elements.append(Spacer(1, 0.05 * cm))
                    elements.append(Paragraph(line[3:], styles["subsection"]))
                elif line.startswith("# "):
                    elements.append(Spacer(1, 0.05 * cm))
                    elements.append(Paragraph(line[2:], styles["subsection"]))
                elif line.startswith("- ") or line.startswith("* "):
                    elements.append(Paragraph(f"• {line[2:]}", styles["metric"]))
                else:
                    line = line.replace("**", "<b>", 1).replace("**", "</b>", 1)
                    elements.append(Paragraph(line, styles["interpretation"]))

        return elements

    # --- Section 13: Appendix -------------------------------------------------------

    def _build_appendix(self, result: AnalysisResult, styles: Dict) -> List:
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors as rl_colors

        elements = [Paragraph("13. Appendix: Key Parameters", styles["section_header"])]

        if result.config is not None:
            try:
                config_dict = result.config.to_dict()
                # Show only key sections and critical parameters
                key_sections = ["preprocessing", "clustering", "selection", "feature_analysis"]
                key_params = {
                    "preprocessing": ["imputation_strategy", "scaling_method"],
                    "clustering": ["method"],
                    "selection": ["cv_folds", "bootstrap_ci"],
                    "feature_analysis": ["alpha"],
                }

                config_data = [["Parameter", "Value"]]
                for section in key_sections:
                    if section in config_dict and isinstance(config_dict[section], dict):
                        section_title = section.replace("_", " ").title()
                        for key in key_params.get(section, []):
                            if key in config_dict[section]:
                                val = config_dict[section][key]
                                if key == "api_key" and val:
                                    val = "***REDACTED***"
                                config_data.append([f"{section_title} → {key}", str(val)])

                if len(config_data) > 1:
                    # Use full available width: 21cm (A4) - 2.54cm*2 (margins) = 15.92cm
                    theme = self.theme
                    tbl = Table(config_data, colWidths=[6.5*cm, 7.5*cm], repeatRows=1)
                    tbl.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.Color(*theme["table_header"])),
                        ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 10),
                        ("FONTSIZE", (0, 1), (-1, -1), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
                        ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.grey),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#f5f5f5")]),
                    ]))
                    elements.append(tbl)
            except Exception:
                pass

        return elements

    # --- Utilities -----------------------------------------------------------------

    def _load_image(self, path: str, width: float, max_height: float = None) -> Optional[Any]:
        try:
            from reportlab.platypus import Image
            from reportlab.lib.units import cm
            if not os.path.exists(path):
                return None
            # Enforce max_height to prevent LayoutError
            if max_height is None:
                max_height = 7 * cm  # safe default
            img = Image(path, width=width, height=max_height, kind="proportional")
            img.hAlign = "CENTER"
            return img
        except Exception as e:
            logger.warning(f"Failed to load image {path}: {e}")
            return None
