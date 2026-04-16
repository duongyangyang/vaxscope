"""
VaxScope Core Utilities

Shared utility functions used across pipeline stages.
"""

import logging
import shutil
import sys
import textwrap
import time
import numpy as np
import pandas as pd
from typing import Optional, List, Union
from functools import wraps


logger = logging.getLogger(__name__)


class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors while preserving VaxScope format."""

    # ANSI color codes
    COLORS = {
        "RESET": "\033[0m",
        "BLUE": "\033[34m",
        "YELLOW": "\033[33m",
        "RED": "\033[91m",
        "CYAN": "\033[36m",
    }

    # Color mapping per log level
    LEVEL_COLORS = {
        logging.DEBUG: COLORS["CYAN"],
        logging.INFO: COLORS["BLUE"],
        logging.WARNING: COLORS["YELLOW"],
        logging.ERROR: COLORS["RED"],
        logging.CRITICAL: COLORS["RED"],
    }

    def __init__(self, fmt=None, datefmt=None, use_color=True):
        """Initialize formatter with optional color support."""
        super().__init__(fmt, datefmt)
        self.use_color = use_color and self._is_tty()

    @staticmethod
    def _is_tty():
        """Check if output is to a terminal."""
        return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()

    def format(self, record):
        """Format log record preserving VaxScope format but adding colors."""
        if not self.use_color:
            # Plain format for non-TTY (pipes, files, IDEs without color support)
            return super().format(record)

        # Get color for this level
        color = self.LEVEL_COLORS.get(record.levelno, self.COLORS["BLUE"])

        # Build standard VaxScope format with colors
        time_str = self.formatTime(record, self.datefmt)
        level_name = record.levelname
        message = record.getMessage()

        # Pad level name BEFORE adding color codes (ANSI codes are invisible
        # but count toward Python's string width calculation)
        padded_level = f"{level_name:<8}"
        colored_level = f"{color}{padded_level}{self.COLORS['RESET']}"

        # Build prefix (plain, no ANSI) to measure visual width for continuation indent
        # Format: "[VaxScope WARNING   HH:MM:SS] "
        plain_prefix = f"[VaxScope {padded_level} {time_str}] "
        indent = " " * len(plain_prefix)

        # Wrap long messages so continuation lines align with message start
        term_width = shutil.get_terminal_size(fallback=(120, 24)).columns
        msg_width = term_width - len(plain_prefix)

        lines = message.splitlines()
        wrapped_lines = []
        for line in lines:
            if len(line) > msg_width:
                wrapped = textwrap.wrap(line, width=msg_width, subsequent_indent="")
                wrapped_lines.extend(wrapped)
            else:
                wrapped_lines.append(line)

        indented_message = ("\n" + indent).join(wrapped_lines)
        formatted = f"[VaxScope {colored_level} {time_str}] {indented_message}"

        # Handle exceptions (also indented)
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            indented_exc = ("\n" + indent).join(exc_text.splitlines())
            formatted += "\n" + indent + indented_exc

        return formatted


def setup_logging(verbose: bool = True, log_file: Optional[str] = None):
    """Configure logging for VaxScope pipeline with colored console output."""
    level = logging.DEBUG if verbose else logging.INFO

    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(
        ColoredFormatter(datefmt="%H:%M:%S", use_color=True)
    )

    handlers = [console_handler]

    # File handler (plain text, no colors)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter(
                "[VaxScope %(levelname)s %(asctime)s] %(message)s",
                datefmt="%H:%M:%S"
            )
        )
        handlers.append(file_handler)

    # Configure root logger at WARNING to silence third-party libraries
    # (httpcore, httpx, openai, sklearn, etc.)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.WARNING)

    # Remove any existing handlers to avoid duplicates
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Add our handlers to the root logger
    for handler in handlers:
        root_logger.addHandler(handler)

    # Set vaxscope logger (and all its children) to the requested level
    vaxscope_logger = logging.getLogger("vaxscope")
    vaxscope_logger.setLevel(level)


def timer(func):
    """Decorator to measure and log execution time of pipeline stages."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"Stage '{func.__name__}' completed in {elapsed:.2f}s")
        return result
    return wrapper


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to [0, 1] range.
    Returns 0.5 for all if no range exists (avoid division by zero).
    """
    min_val = np.nanmin(scores)
    max_val = np.nanmax(scores)
    if max_val == min_val:
        return np.full_like(scores, 0.5, dtype=float)
    return (scores - min_val) / (max_val - min_val)


def validate_dataframe(
    df: pd.DataFrame,
    min_rows: int = 4,
    min_cols: int = 1,
    require_numeric: bool = True,
) -> List[str]:
    """
    Validate a DataFrame for use in the pipeline.

    Returns:
        List of error messages (empty if valid).
    """
    errors = []

    if df is None:
        errors.append("DataFrame is None")
        return errors

    if not isinstance(df, pd.DataFrame):
        errors.append(f"Expected pd.DataFrame, got {type(df)}")
        return errors

    if len(df) < min_rows:
        errors.append(f"DataFrame has {len(df)} rows, minimum required is {min_rows}")

    if len(df.columns) < min_cols:
        errors.append(f"DataFrame has {len(df.columns)} columns, minimum required is {min_cols}")

    if require_numeric:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 1:
            errors.append("DataFrame has no numeric columns")

    return errors


def cast_non_numeric_to_na(
    df: pd.DataFrame, exclude_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Cast non-numeric string values to NaN, similar to immunaut's castAllStringsToNA.

    Preserves specified exclude_columns as-is.
    """
    exclude_columns = exclude_columns or []
    df = df.copy()
    cols_to_process = [c for c in df.columns if c not in exclude_columns]

    for col in cols_to_process:
        # Match all string-like dtypes: object, category, StringDtype, and legacy str
        dtype = df[col].dtype
        is_string_like = (
            dtype == object
            or pd.api.types.is_string_dtype(dtype)
            or str(dtype) in ("string", "str", "category")
        )
        if is_string_like:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def generate_file_header(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a file header mapping original column names to remapped names.
    Mirrors immunaut's generate_file_header function.
    """
    original_names = df.columns.tolist()
    remapped_names = [f"column{i}" for i in range(len(original_names))]
    return pd.DataFrame({"original": original_names, "remapped": remapped_names})


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is 0."""
    if denominator == 0:
        return default
    return numerator / denominator


def get_numeric_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Get list of numeric column names, excluding specified columns."""
    exclude = exclude or []
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]


def compute_weighted_combination(
    scores: dict, weights: dict, normalize: bool = True
) -> float:
    """
    Compute weighted combination of scores.

    Args:
        scores: Dict of {metric_name: score_value}
        weights: Dict of {metric_name: weight}
        normalize: Whether to normalize scores before combining

    Returns:
        Combined weighted score.
    """
    total_weight = sum(weights.get(k, 0) for k in scores)
    if total_weight == 0:
        return 0.0

    combined = 0.0
    for metric, score in scores.items():
        weight = weights.get(metric, 0)
        if normalize and not np.isnan(score):
            combined += weight * score
        elif not np.isnan(score):
            combined += weight * score

    return safe_divide(combined, total_weight)


def save_analysis_log(result: "AnalysisResult", output_dir: Optional[str] = None) -> str:
    """
    Save analysis configuration and results to a log file.

    Args:
        result: AnalysisResult object from VaxScope pipeline
        output_dir: Directory to save log file (default: current directory)

    Returns:
        Path to the saved log file
    """
    from pathlib import Path
    import json
    from datetime import datetime

    if output_dir is None:
        output_dir = "."

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate timestamp for log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_path / f"vaxscope_log_{timestamp}.txt"

    with open(log_file, "w") as f:
        # Header
        f.write("=" * 80 + "\n")
        f.write("VaxScope Analysis Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # ── Configuration ──
        f.write("─" * 80 + "\n")
        f.write("CONFIGURATION\n")
        f.write("─" * 80 + "\n")
        if result.config:
            config_dict = result.config.__dict__
            for key, value in config_dict.items():
                if hasattr(value, '__dict__'):
                    f.write(f"\n{key}:\n")
                    for sub_key, sub_value in value.__dict__.items():
                        f.write(f"  {sub_key}: {sub_value}\n")
                else:
                    f.write(f"{key}: {value}\n")

        # ── Data Summary ──
        f.write("\n" + "─" * 80 + "\n")
        f.write("DATA SUMMARY\n")
        f.write("─" * 80 + "\n")
        if result.original_data is not None:
            f.write(f"Original data: {result.original_data.shape[0]} samples × {result.original_data.shape[1]} columns\n")
        if result.preprocessed_data is not None:
            f.write(f"Preprocessed data: {result.preprocessed_data.shape[0]} samples × {result.preprocessed_data.shape[1]} columns\n")

        # ── Clustering Results ──
        f.write("\n" + "─" * 80 + "\n")
        f.write("CLUSTERING RESULTS\n")
        f.write("─" * 80 + "\n")
        if result.best_cluster:
            bc = result.best_cluster
            f.write(f"Method: {bc.method_display_name}\n")
            f.write(f"Number of clusters: {bc.n_clusters}\n")
            if bc.silhouette_score is not None:
                f.write(f"Silhouette Score: {bc.silhouette_score:.4f}\n")
            if bc.stability_score is not None:
                f.write(f"Stability Score: {bc.stability_score:.4f}\n")
            if bc.composite_score is not None:
                f.write(f"Composite Score: {bc.composite_score:.4f}\n")
            if bc.cluster_sizes:
                f.write(f"Cluster sizes: {bc.cluster_sizes}\n")
        else:
            f.write("No clustering results available\n")

        # ── ML Results ──
        f.write("\n" + "─" * 80 + "\n")
        f.write("ML MODEL RESULTS\n")
        f.write("─" * 80 + "\n")
        if result.best_ml_model:
            bm = result.best_ml_model
            f.write(f"Model: {bm.model_name}\n")
            if bm.auroc is not None:
                f.write(f"AUROC: {bm.auroc:.4f}\n")
            if bm.macro_f1 is not None:
                f.write(f"Macro F1: {bm.macro_f1:.4f}\n")
            if bm.accuracy is not None:
                f.write(f"Accuracy: {bm.accuracy:.4f}\n")
            if bm.cv_mean is not None:
                f.write(f"CV Mean AUROC: {bm.cv_mean:.4f} ± {bm.cv_std:.4f}\n")
        else:
            f.write("No ML results available\n")

        # ── Feature Analysis ──
        f.write("\n" + "─" * 80 + "\n")
        f.write("FEATURE ANALYSIS\n")
        f.write("─" * 80 + "\n")
        if result.feature_analysis:
            fa = result.feature_analysis
            f.write(f"Significant features: {fa.n_significant} / {fa.total_features_tested}\n")
            f.write(f"Statistical test used: {fa.stat_test_used}\n")
            if fa.feature_ranking is not None:
                f.write("\nTop features:\n")
                f.write(fa.feature_ranking.head(10).to_string(index=False))
                f.write("\n")
        else:
            f.write("No feature analysis available\n")

        # ── ISE Results (if available) ──
        if result.outcome_analysis or result.biomarker_panel or result.cop_assessment:
            f.write("\n" + "─" * 80 + "\n")
            f.write("IMMUNE SIGNATURE EXPLORATION (ISE) RESULTS\n")
            f.write("─" * 80 + "\n")

            if result.outcome_analysis:
                f.write("\nOutcome Analysis:\n")
                oa = result.outcome_analysis
                f.write(f"  Outcome column: {oa.outcome_column}\n")
                f.write(f"  Outcome type: {oa.outcome_type}\n")
                f.write(f"  Test: {oa.test_name}\n")
                f.write(f"  p-value: {oa.p_value:.4f}\n")

            if result.biomarker_panel:
                f.write("\nBiomarker Panel:\n")
                bp = result.biomarker_panel
                f.write(f"  Selected biomarkers: {bp.selected_biomarkers}\n")
                f.write(f"  Panel AUROC: {bp.panel_auroc:.4f}\n")

            if result.cop_assessment:
                f.write("\nCoP Assessment:\n")
                cop = result.cop_assessment
                f.write(f"  Classification: {cop.classification}\n")
                f.write(f"  Summary: {cop.summary}\n")

        # ── Pipeline Log ──
        f.write("\n" + "─" * 80 + "\n")
        f.write("PIPELINE LOG\n")
        f.write("─" * 80 + "\n")
        for log_msg in result.pipeline_log:
            f.write(f"  ✓ {log_msg}\n")

        # ── Warnings ──
        if result.warnings:
            f.write("\n" + "─" * 80 + "\n")
            f.write("WARNINGS\n")
            f.write("─" * 80 + "\n")
            for warning in result.warnings:
                f.write(f"  ! {warning}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("End of Log\n")
        f.write("=" * 80 + "\n")

    logger.info(f"Analysis log saved to: {log_file}")
    return str(log_file)

