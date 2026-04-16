"""
VaxScope Pipeline Orchestrator

Stages:
  1. Preprocessing      -> DataPreprocessor
  2. Reduction          -> DimensionalityReducer (visualization only)
  3. Clustering         -> ClusterEngine (on feature space, not t-SNE)
  4. Evaluation         -> ClusterEvaluator (composite score + stability)
  5. ML Selection       -> ModelSelector (k-fold CV, cluster separability)
  6. Feature Analysis   -> FeatureAnalyzer (stats + SHAP + pairwise + caveats)
  7. Outcome Linking    -> OutcomeLinker (cluster-outcome, odds ratios) [ISE]
  8. Panel Discovery    -> PanelDiscovery (stability selection, stepwise) [ISE]
  9. Threshold Optim.   -> ThresholdOptimizer (Youden's J, signature card) [ISE]
 10. CoP Assessment     -> CoPAssessor (Prentice criteria, mediation) [ISE]
 11. Interpretation     -> LLMInterpreter (rich prompt with validation context)
 12. Reporting          -> PDFReportGenerator
"""

import logging
import time
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from vaxscope.config.settings import VaxScopeConfig
from vaxscope.core.models import AnalysisResult
from vaxscope.core.utils import setup_logging, validate_dataframe, get_numeric_columns, save_analysis_log
from vaxscope.stages.preprocessing import DataPreprocessor
from vaxscope.stages.reduction import DimensionalityReducer
from vaxscope.stages.clustering import ClusterEngine
from vaxscope.stages.clustering.clusterer import OUTLIER_LABEL
from vaxscope.stages.evaluation import ClusterEvaluator
from vaxscope.stages.selection import ModelSelector
from vaxscope.stages.feature_analysis import FeatureAnalyzer
from vaxscope.stages.interpretation import LLMInterpreter
from vaxscope.stages.outcome import OutcomeLinker, CoPAssessor
from vaxscope.stages.panel import PanelDiscovery, ThresholdOptimizer
from vaxscope.visualization.plotter import VisualizationEngine
from vaxscope.utils.report_generator import PDFReportGenerator


# ── Scoped delay handler (replaces global monkey-patch) ──────────────────────

class _DelayHandler(logging.Handler):
    """Adds a small delay after each log record for UX pacing."""
    def __init__(self, delay: float = 0.3):
        super().__init__()
        self.delay = delay

    def emit(self, record):
        time.sleep(self.delay)


_vaxscope_logger = logging.getLogger("vaxscope")
_vaxscope_logger.addHandler(_DelayHandler(0.3))

logger = logging.getLogger(__name__)


class VaxScopePipeline:
    """
    Complete VaxScope analysis pipeline.
    """

    def __init__(self, config: Optional[VaxScopeConfig] = None, verbose: bool = True):
        self.config = config or VaxScopeConfig()
        setup_logging(verbose=self.config.verbose)
        logger.info("VaxScope Pipeline initialized")
        logger.info(f"  Clustering: {self.config.clustering.method}")
        logger.info(f"  Reduction:  {self.config.reduction.method}")
        logger.info(f"  LLM:        {self.config.llm.provider}")

    def run(
        self,
        data: pd.DataFrame,
        run_ml: bool = True,
        run_feature_analysis: bool = True,
        run_interpretation: bool = True,
        generate_report: bool = False,
        report_output_dir: Optional[str] = None,
        outcome_column: Optional[str] = None,
        treatment_column: Optional[str] = None,
    ) -> AnalysisResult:
        logger.info("=" * 60)
        logger.info("Starting VaxScope Analysis Pipeline")
        logger.info("=" * 60)

        result = AnalysisResult(original_data=data.copy(), config=self.config)

        # Validate
        errors = validate_dataframe(data, min_rows=4, require_numeric=True)
        if errors:
            for err in errors:
                result.add_warning(err)

        result.add_log(f"Input: {data.shape[0]} samples × {data.shape[1]} features")

        # ── 1. Preprocessing ──────────────────────────────────────────────
        logger.info("── Stage 1: Preprocessing ──────────────────────────")
        try:
            preprocessor = DataPreprocessor(
                config=self.config.preprocessing,
                random_state=self.config.random_state,
            )
            preprocessed_df = preprocessor.fit_transform(data)
            result.preprocessed_data = preprocessed_df
            result.add_log(
                f"Preprocessing: {preprocessed_df.shape[0]} samples × "
                f"{preprocessed_df.shape[1]} features retained"
            )
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            result.add_warning(f"Preprocessing failed: {e}. Using original data.")
            preprocessed_df = data.copy()
            result.preprocessed_data = preprocessed_df

        # ── 2. Dimensionality Reduction ───────────────────────────────────
        logger.info("── Stage 2: Dimensionality Reduction ───────────────")
        try:
            reducer = DimensionalityReducer(
                config=self.config.reduction,
                random_state=self.config.random_state,
            )
            reduction_result = reducer.fit_transform(
                preprocessed_df,
                grouping_variables=self.config.preprocessing.grouping_variables,
            )
            result.reduction_result = reduction_result
            result.add_log(
                f"{self.config.reduction.method.upper()} embedding: "
                f"{reduction_result.embeddings.shape}"
            )
        except Exception as e:
            logger.error(f"Reduction failed: {e}")
            raise RuntimeError(f"Dimensionality reduction failed: {e}") from e

        # ── 3. Clustering (on feature space, NOT t-SNE) ─────────────────
        logger.info("── Stage 3: Clustering ──────────────────────────────")
        try:
            clustering_data = self._prepare_clustering_data(preprocessed_df)
            result.clustering_data = clustering_data
            result.validation_metadata["clustering_space"] = "feature"
            result.validation_metadata["clustering_n_features"] = clustering_data.shape[1]

            cluster_engine = ClusterEngine(
                config=self.config.clustering,
                random_state=self.config.random_state,
            )
            cluster_results = cluster_engine.cluster(
                data=clustering_data,
            )
            result.cluster_results = cluster_results
            result.add_log(f"Clustering: {len(cluster_results)} configurations generated (feature space)")
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            raise RuntimeError(f"Clustering failed: {e}") from e

        # ── 4. Cluster Evaluation ─────────────────────────────────────────
        logger.info("── Stage 4: Cluster Evaluation ─────────────────────")
        try:
            evaluator = ClusterEvaluator(config=self.config.evaluation)
            best_cluster = evaluator.select_best(
                cluster_results=cluster_results,
                data=clustering_data,
            )
            result.best_cluster = best_cluster
            result.add_log(
                f"Best cluster: {best_cluster.n_clusters} clusters via "
                f"{best_cluster.method_display_name} "
                f"(eval method: {self.config.evaluation.pick_best_method})"
            )
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            result.best_cluster = cluster_results[0] if cluster_results else None
            result.add_warning(f"Cluster evaluation failed: {e}")

        self._attach_cluster_labels(result, preprocessed_df)

        # ── 5. ML Model Selection ─────────────────────────────────────────
        if run_ml and result.best_cluster is not None:
            logger.info("── Stage 5: ML Model Selection ─────────────────────")
            try:
                ml_data = self._build_ml_dataset(result, data)
                if ml_data is not None:
                    selector = ModelSelector(config=self.config.selection)
                    ml_results, is_binary = selector.run(ml_data)
                    result.ml_results = ml_results
                    result.best_ml_model = ml_results[0] if ml_results else None
                    result.ml_ready_data = ml_data

                    if ml_results:
                        best_auroc = ml_results[0].auroc
                        auroc_str = f"{best_auroc:.4f}" if best_auroc is not None else "N/A"
                        result.add_log(
                            f"ML: {len(ml_results)} models, best AUROC={auroc_str} "
                            f"({ml_results[0].model_name})"
                        )

                    # SIMON re-evaluation
                    if (
                        self.config.evaluation.pick_best_method == "simon"
                        and len(cluster_results) > 1
                        and ml_results
                    ):
                        logger.info("Running SIMON cluster re-evaluation...")
                        auroc_scores = []
                        for cr in cluster_results:
                            temp_ml = self._build_ml_dataset_from_cluster(data, cr)
                            if temp_ml is not None:
                                temp_results, _ = selector.run(temp_ml)
                                auroc = selector.compute_average_auroc(temp_results)
                            else:
                                auroc = 0.0
                            auroc_scores.append(auroc)

                        simon_best = evaluator.select_best_with_simon(
                            cluster_results=cluster_results,
                            auroc_scores=auroc_scores,
                            weights=self.config.evaluation.weights,
                        )
                        result.best_cluster = simon_best
                        self._attach_cluster_labels(result, preprocessed_df)
                        result.add_log("SIMON re-evaluation complete")

            except Exception as e:
                logger.error(f"ML selection failed: {e}")
                result.add_warning(f"ML selection failed: {e}")

        # ── 6. Feature Analysis ───────────────────────────────────────────
        if run_feature_analysis and result.best_cluster is not None:
            logger.info("── Stage 6: Feature Analysis ────────────────────────")
            try:
                analyzer = FeatureAnalyzer(config=self.config.feature_analysis)
                feature_analysis = analyzer.analyze(result)
                result.feature_analysis = feature_analysis
                result.add_log(
                    f"Feature analysis: {feature_analysis.n_significant}/"
                    f"{feature_analysis.total_features_tested} features significant"
                )
            except Exception as e:
                logger.warning(f"Feature analysis failed: {e}")
                result.add_warning(f"Feature analysis failed: {e}")

        # ── 7. Outcome Linking (ISE) ─────────────────────────────────────
        if (
            outcome_column
            and outcome_column in data.columns
            and result.best_cluster is not None
        ):
            logger.info("── Stage 7: Outcome Linking ──────────────────────────")
            try:
                linker = OutcomeLinker(config=self.config.outcome)
                result.outcome_analysis = linker.analyze(
                    labels=result.best_cluster.labels,
                    outcome=data[outcome_column],
                    outcome_column=outcome_column,
                )
                oa = result.outcome_analysis
                result.add_log(
                    f"Outcome linking: {oa.outcome_type}, "
                    f"{oa.test_name} p={oa.p_value:.2e}"
                )
            except Exception as e:
                logger.warning(f"Outcome linking failed: {e}")
                result.add_warning(f"Outcome linking failed: {e}")

        # ── 8. Biomarker Panel Discovery (ISE) ───────────────────────────
        if (
            result.outcome_analysis is not None
            and result.preprocessed_data is not None
            and outcome_column is not None
        ):
            logger.info("── Stage 8: Biomarker Panel Discovery ──────────────")
            try:
                discoverer = PanelDiscovery(config=self.config.panel_discovery)
                # Get numeric features only (exclude grouping vars)
                numeric_cols = get_numeric_columns(
                    result.preprocessed_data,
                    exclude=self.config.preprocessing.grouping_variables or [],
                )
                panel_features = result.preprocessed_data[numeric_cols]
                result.biomarker_panel = discoverer.discover(
                    features=panel_features,
                    outcome=data[outcome_column],
                )
                bp = result.biomarker_panel
                result.add_log(
                    f"Panel discovery: {len(bp.selected_biomarkers)} biomarkers, "
                    f"AUROC={bp.panel_auroc:.4f}"
                )
            except Exception as e:
                logger.warning(f"Panel discovery failed: {e}")
                result.add_warning(f"Panel discovery failed: {e}")

        # ── 9. Threshold Optimization (ISE) ──────────────────────────────
        if result.biomarker_panel is not None and result.biomarker_panel.selected_biomarkers:
            logger.info("── Stage 9: Threshold Optimization ─────────────────")
            try:
                optimizer = ThresholdOptimizer(config=self.config.threshold)
                panel_cols = [c for c in result.biomarker_panel.selected_biomarkers
                              if c in result.preprocessed_data.columns]
                result.biomarker_panel.thresholds = optimizer.optimize(
                    features=result.preprocessed_data[panel_cols],
                    outcome=data[outcome_column],
                )
                if self.config.threshold.generate_signature_card:
                    result.signature_card = optimizer.build_signature_card(
                        features=result.preprocessed_data,
                        outcome=data[outcome_column],
                        panel=result.biomarker_panel,
                    )
                n_thresh = len(result.biomarker_panel.thresholds)
                result.add_log(f"Threshold optimization: {n_thresh} cutoffs computed")
                if result.signature_card:
                    result.add_log(
                        f"Signature card: {len(result.signature_card.rules)} rules, "
                        f"PPV={result.signature_card.ppv:.4f}"
                    )
            except Exception as e:
                logger.warning(f"Threshold optimization failed: {e}")
                result.add_warning(f"Threshold optimization failed: {e}")

        # ── 10. CoP Assessment (ISE) ─────────────────────────────────────
        if result.biomarker_panel is not None and result.biomarker_panel.selected_biomarkers:
            logger.info("── Stage 10: CoP Assessment ────────────────────────")
            try:
                assessor = CoPAssessor(config=self.config.cop)
                treatment_series = None
                if treatment_column and treatment_column in data.columns:
                    treatment_series = data[treatment_column]
                result.cop_assessment = assessor.assess(
                    features=result.preprocessed_data,
                    outcome=data[outcome_column],
                    panel=result.biomarker_panel,
                    treatment=treatment_series,
                )
                result.add_log(
                    f"CoP assessment: {result.cop_assessment.classification}"
                )
            except Exception as e:
                logger.warning(f"CoP assessment failed: {e}")
                result.add_warning(f"CoP assessment failed: {e}")

        # ── 11. LLM Interpretation ───────────────────────────────────────
        if run_interpretation:
            logger.info("── Stage 11: LLM Interpretation ────────────────────")
            try:
                interpreter = LLMInterpreter(config=self.config.llm)
                interpretation = interpreter.interpret(result)
                result.llm_interpretation = interpretation
                result.add_log(f"LLM interpretation: {len(interpretation or '')} chars")
            except Exception as e:
                logger.warning(f"LLM interpretation failed: {e}")
                result.llm_interpretation = ""
                result.add_warning(f"LLM unavailable: {e}")

        # ── Cluster profiles ──────────────────────────────────────────────
        self._compute_cluster_profiles(result)

        # ── 12. Report Generation ─────────────────────────────────────────
        if generate_report:
            logger.info("── Stage 12: PDF Report ─────────────────────────────")
            try:
                report_path = self.generate_report(result, output_dir=report_output_dir)
                result.add_log(f"Report: {report_path}")
            except Exception as e:
                logger.warning(f"Report failed: {e}")

        logger.info("=" * 60)
        logger.info("VaxScope Pipeline Complete")
        for log_line in result.pipeline_log:
            logger.info(f"  ✓ {log_line}")
        if result.warnings:
            for w in result.warnings:
                logger.warning(f"  ! {w}")
        logger.info("=" * 60)

        # Save analysis log with configuration and results
        log_output_dir = report_output_dir or "."
        save_analysis_log(result, output_dir=log_output_dir)

        return result

    def generate_report(
        self,
        result: AnalysisResult,
        output_dir: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> str:
        report_config = self.config.report
        if output_dir:
            report_config.output_dir = output_dir
        generator = PDFReportGenerator(
            config=report_config,
            viz_config=self.config.visualization,
        )
        return generator.generate(result, output_path=output_path)

    def generate_visualizations(self, result: AnalysisResult, output_dir: str) -> Dict[str, str]:
        viz_engine = VisualizationEngine(self.config.visualization)
        return viz_engine.generate_all(result, output_dir)

    # ── Private ───────────────────────────────────────────────────────────────

    def _prepare_clustering_data(self, preprocessed_df: pd.DataFrame) -> np.ndarray:
        """
        Prepare feature-space data for clustering.

        Extracts numeric columns (excluding grouping variables), handles NaN,
        and applies PCA if dimensionality exceeds 50 (preserving 95% variance).
        Returns a numpy array suitable for all clustering algorithms.
        """
        exclude = self.config.preprocessing.grouping_variables or []
        numeric_cols = get_numeric_columns(preprocessed_df, exclude=exclude)

        if not numeric_cols:
            raise ValueError("No numeric columns available for clustering")

        data = preprocessed_df[numeric_cols].copy()
        # Fill any remaining NaN with column medians
        if data.isnull().any().any():
            data = data.fillna(data.median())

        arr = data.values

        # Apply PCA for high-dimensional data
        if arr.shape[1] > 50:
            n_components = min(arr.shape[0] - 1, arr.shape[1])
            pca = PCA(n_components=n_components, random_state=self.config.random_state)
            pca.fit(arr)
            cumvar = np.cumsum(pca.explained_variance_ratio_)
            n_keep = int(np.argmax(cumvar >= 0.95)) + 1
            n_keep = max(2, min(n_keep, 50))

            pca_reduced = PCA(n_components=n_keep, random_state=self.config.random_state)
            arr = pca_reduced.fit_transform(arr)
            logger.info(f"Clustering PCA: {data.shape[1]} features -> {n_keep} components (95% variance)")

        logger.info(f"Clustering data prepared: {arr.shape[0]} samples x {arr.shape[1]} dimensions")
        return arr

    def _attach_cluster_labels(self, result: AnalysisResult, preprocessed_df: pd.DataFrame):
        if result.best_cluster is None:
            return
        labels = result.best_cluster.labels
        cluster_col = "vaxscope_cluster"
        if len(result.original_data) == len(labels):
            clustered = result.original_data.copy()
            clustered[cluster_col] = labels
            result.clustered_data = clustered
        else:
            result.add_warning(
                f"Sample mismatch: original={len(result.original_data)}, labels={len(labels)}"
            )

    def _build_ml_dataset(self, result: AnalysisResult, original_data: pd.DataFrame):
        if result.best_cluster is None:
            return None
        return self._build_ml_dataset_from_cluster(original_data, result.best_cluster)

    def _build_ml_dataset_from_cluster(self, data: pd.DataFrame, cluster_result):
        if len(data) != len(cluster_result.labels):
            return None
        ml_data = data.copy()
        cluster_col = self.config.selection.outcome_column
        ml_data[cluster_col] = cluster_result.labels
        if self.config.clustering.exclude_outliers:
            ml_data = ml_data[ml_data[cluster_col] != OUTLIER_LABEL]
        cols = [cluster_col] + [c for c in ml_data.columns if c != cluster_col]
        return ml_data[cols]

    def _compute_cluster_profiles(self, result: AnalysisResult):
        if result.clustered_data is None or result.best_cluster is None:
            return
        cluster_col = "vaxscope_cluster"
        if cluster_col not in result.clustered_data.columns:
            return
        df = result.clustered_data[result.clustered_data[cluster_col] != OUTLIER_LABEL]
        numeric_cols = get_numeric_columns(df, exclude=[cluster_col])
        if numeric_cols:
            try:
                result.cluster_profiles = df.groupby(cluster_col)[numeric_cols].mean()
            except Exception as e:
                logger.warning(f"Cluster profiles failed: {e}")
