"""
VaxScope Full Pipeline — Complete ISE Analysis
================================================
Load any CSV → preprocess → cluster → ML validation → feature analysis
→ outcome linking → biomarker panel → thresholds → CoP assessment → PDF report.

Usage:
  python examples/full_pipeline.py --data data.csv --outcome-col responder
  python examples/full_pipeline.py --data data.csv --features col1 col2 col3 --outcome-col label
  python examples/full_pipeline.py --data data.csv --outcome-col label --treatment-col group --openai-key sk-...
  python examples/full_pipeline.py --data data.csv --outcome-col label --no-report
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

try:
    from vaxscope import VaxScopePipeline, VaxScopeConfig
    from vaxscope.config.settings import LLMConfig
    from vaxscope.core.utils import setup_logging
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from vaxscope import VaxScopePipeline, VaxScopeConfig
    from vaxscope.config.settings import LLMConfig
    from vaxscope.core.utils import setup_logging

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("seaborn").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

CLASSIFICATION_EXPLANATIONS = {
    "absolute_cop": (
        "All 4 Prentice criteria met — full statistical surrogate for vaccine efficacy."
    ),
    "relative_cop": (
        "Criteria 1-2 met, partial mediation — relative correlate of protection."
    ),
    "correlate_of_risk": (
        "Criterion 2 met only — biomarker predicts individual protection risk."
    ),
    "not_established": (
        "No significant relationship between biomarker and protection outcome detected."
    ),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame, feature_args: list, exclude: list) -> list:
    if feature_args:
        missing = [c for c in feature_args if c not in df.columns]
        if missing:
            print(f"[ERROR] Feature columns not found: {missing}")
            sys.exit(1)
        return feature_args
    exclude_set = set(exclude)
    features = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_set]
    if not features:
        print("[ERROR] No numeric feature columns found. Use --features to specify them.")
        sys.exit(1)
    logger.info("Auto-detected %d numeric feature columns", len(features))
    return features


def sec(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ── Print stages ──────────────────────────────────────────────────────────────

def print_clustering(result) -> None:
    sec("Stages 1–4: Preprocessing → Reduction → Clustering → Evaluation")
    best = result.best_cluster
    if best is None:
        print("  No clustering result.")
        return
    print(f"\n  Method    : {best.method_display_name}")
    print(f"  Clusters  : {best.n_clusters}")
    sil = best.silhouette_score
    stab = best.stability_score
    comp = best.composite_score
    print(f"  Silhouette: {sil:.4f}" if sil is not None else "  Silhouette: N/A")
    print(f"  Stability : {stab:.4f}" if stab is not None else "  Stability : N/A")
    print(f"  Composite : {comp:.4f}" if comp is not None else "  Composite : N/A")
    if best.cluster_sizes:
        print("\n  Cluster sizes:")
        for cid, n in sorted(best.cluster_sizes.items()):
            tag = " (outliers)" if cid == -1 else ""
            print(f"    Cluster {cid}{tag}: {n}")
    if result.best_ml_model is not None:
        ml = result.best_ml_model
        auroc = f"{ml.auroc:.4f}" if ml.auroc is not None else "N/A"
        cv = (f"  (CV: {ml.cv_mean:.4f} ± {ml.cv_std:.4f})"
              if ml.cv_mean is not None else "")
        print(f"\n  ML separability ({ml.model_name}): AUROC = {auroc}{cv}")


def print_feature_analysis(result) -> None:
    fa = result.feature_analysis
    if fa is None:
        return
    sec("Stage 6: Feature Analysis")
    print(f"\n  {fa.n_significant}/{fa.total_features_tested} features significant (BH-corrected)")
    if fa.feature_ranking is not None and not fa.feature_ranking.empty:
        print(f"\n  {'#':<4} {'Feature':<24} {'Effect':<10} {'p_adj'}")
        print("  " + "-" * 48)
        for rank, (_, row) in enumerate(fa.feature_ranking.head(10).iterrows(), 1):
            feat = str(row.get("feature", ""))
            effect = row.get("effect_size", float("nan"))
            p_adj = row.get("p_adjusted", row.get("adjusted_p_value", float("nan")))
            effect_str = f"{effect:.3f}" if not pd.isna(effect) else "N/A"
            p_adj_str = f"{p_adj:.2e}" if not pd.isna(p_adj) else "N/A"
            print(f"  {rank:<4} {feat:<24} {effect_str:<10} {p_adj_str}")


def print_outcome_analysis(result) -> None:
    sec("Stage 7: Cluster-Outcome Association")
    if result.outcome_analysis is None:
        print("  (skipped — no --outcome-col provided)")
        return
    oa = result.outcome_analysis
    cramers = f"{oa.cramers_v:.2f}" if oa.cramers_v is not None else "N/A"
    print(f"\n  Outcome : {oa.outcome_column}  ({oa.outcome_type})")
    print(f"  Test    : {oa.test_name}  |  Cramér's V: {cramers}  |  p = {oa.p_value:.2e}")
    if oa.cluster_outcome_table is not None and not oa.cluster_outcome_table.empty:
        print()
        tbl = oa.cluster_outcome_table
        or_map = {}
        if oa.odds_ratios is not None and not oa.odds_ratios.empty:
            for _, row in oa.odds_ratios.iterrows():
                or_map[int(row.get("cluster", -99))] = row
        header = f"  {'Cluster':<8} {'N':<5} {'Positive':<10} {'Rate':<9} {'OR':<8} {'95% CI':<14} p"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for _, row in tbl.iterrows():
            cid = int(row.get("cluster", row.name))
            n = int(row.get("n", 0))
            pos = int(row.get("n_positive", row.get("n_outcome", 0)))
            rate = row.get("protection_rate", row.get("outcome_rate", pos / n if n else 0))
            if cid in or_map:
                r = or_map[cid]
                or_val = r.get("odds_ratio", r.get("OR"))
                ci_lo = r.get("or_ci_lower", r.get("ci_lower"))
                ci_hi = r.get("or_ci_upper", r.get("ci_upper"))
                p = r.get("p_value", r.get("p"))
                if or_val is None or pd.isna(or_val):
                    or_s, ci_s, p_s = "ref", "—", "—"
                else:
                    or_s = f"{or_val:.2f}"
                    ci_s = f"[{ci_lo:.1f},{ci_hi:.1f}]" if ci_lo is not None else "N/A"
                    p_s = "<0.001" if p is not None and p < 0.001 else (f"{p:.3f}" if p else "N/A")
            else:
                or_s, ci_s, p_s = "N/A", "N/A", "N/A"
            print(f"  {cid:<8} {n:<5} {pos:<10} {rate*100:.1f}%    {or_s:<8} {ci_s:<14} {p_s}")


def print_biomarker_panel(result, n_total: int) -> None:
    sec("Stage 8: Minimal Biomarker Panel")
    if result.biomarker_panel is None:
        print("  (skipped — requires --outcome-col)")
        return
    bp = result.biomarker_panel
    n_panel = len(bp.selected_biomarkers)
    print(f"\n  Method: {bp.selection_method.replace('_', ' ').title()}  |  Max panel size: 5")
    print(f"\n  {'Rank':<6} {'Biomarker':<24} {'Importance':<12} {'Solo AUROC'}")
    print("  " + "-" * 54)
    for rank, bm in enumerate(bp.selected_biomarkers, 1):
        importances = bp.importances
        has_imp = importances is not None and not (hasattr(importances, '__len__') and len(importances) == 0) and bm in importances
        imp = float(importances[bm]) if has_imp else float("nan")
        solo = bp.individual_aurocs.get(bm, float("nan"))
        imp_str = f"{imp:.3f}" if not pd.isna(imp) else "N/A"
        solo_str = f"{solo:.2f}" if not pd.isna(solo) else "N/A"
        print(f"  {rank:<6} {bm:<24} {imp_str:<12} {solo_str}")
    ci_lo, ci_hi = bp.panel_auroc_ci
    ci_s = f"[{ci_lo:.2f}–{ci_hi:.2f}]" if ci_lo and ci_hi else "N/A"
    print(f"\n  Panel AUROC: {bp.panel_auroc:.2f}  {ci_s}")
    print(f"  ({n_panel} of {n_total} features → {bp.panel_auroc*100:.0f}% discrimination)")


def print_signature_card(result) -> None:
    sec("Stage 9: Immune Signature Card")
    if result.signature_card is None:
        print("  (skipped — requires threshold optimization)")
        return
    sc = result.signature_card
    if sc.rules:
        for i, rule in enumerate(sc.rules):
            print(f"  {'IF  ' if i == 0 else 'AND '} {rule}")
    prob = f"{sc.prediction_probability*100:.0f}%" if sc.prediction_probability else "N/A"
    sens = f"{sc.sensitivity*100:.0f}%" if sc.sensitivity else "N/A"
    spec = f"{sc.specificity*100:.0f}%" if sc.specificity else "N/A"
    print(f"  THEN → {prob} probability of positive outcome")
    print(f"         Sensitivity: {sens}  |  Specificity: {spec}")
    if sc.clinical_action:
        print(f"\n  Clinical action: {sc.clinical_action}")


def print_cop(result) -> None:
    sec("Stage 10: Correlates of Protection (Prentice Criteria)")
    if result.cop_assessment is None:
        print("  (skipped — requires outcome and treatment columns)")
        return
    cop = result.cop_assessment

    def yn(v):
        return "YES" if v is True else ("NO" if v is False else "N/A")

    print(f"\n  Criterion 1 — Vaccine affects biomarker    : {yn(cop.criterion_1_met)}")
    print(f"    ({cop.criterion_1_evidence or 'treatment column not provided'})")
    print(f"\n  Criterion 2 — Biomarker predicts outcome   : {yn(cop.criterion_2_met)}")
    print(f"    ({cop.criterion_2_evidence or 'panel AUROC required'})")
    c3_pct = (f"{cop.ve_explained_proportion*100:.0f}% mediated"
              if cop.ve_explained_proportion is not None else None)
    c3_note = c3_pct or cop.criterion_3_evidence or "mediation not run"
    if cop.ve_explained_proportion is not None and 0.2 < cop.ve_explained_proportion < 0.8:
        c3_disp = "PARTIAL"
    else:
        c3_disp = yn(cop.criterion_3_met)
    print(f"\n  Criterion 3 — Biomarker explains VE        : {c3_disp}")
    print(f"    ({c3_note})")
    print(f"\n  Criterion 4 — Full statistical surrogate   : {yn(cop.criterion_4_met)}")
    print(f"    ({cop.criterion_4_evidence or 'all prior criteria required'})")
    classification = cop.classification or "not_established"
    explanation = CLASSIFICATION_EXPLANATIONS.get(classification,
                                                   CLASSIFICATION_EXPLANATIONS["not_established"])
    print(f"\n  → Classification: {classification.replace('_', ' ').upper()}")
    print(f"    ({explanation})")
    if cop.summary:
        print(f"\n  Summary: {cop.summary}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # Set up VaxScope logging with proper format
    setup_logging(verbose=True)

    parser = argparse.ArgumentParser(
        description="VaxScope full pipeline — complete ISE analysis for any CSV dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", required=True, help="Path to input CSV file")
    parser.add_argument("--features", nargs="+", default=[], metavar="COL",
                        help="Feature columns (default: all numeric columns)")
    parser.add_argument("--grouping-cols", nargs="+", default=[], metavar="COL",
                        help="Non-feature columns to keep (IDs, labels, etc.)")
    parser.add_argument("--outcome-col", default=None,
                        help="Binary outcome column for stages 7-10")
    parser.add_argument("--treatment-col", default=None,
                        help="Treatment/group column for Prentice criteria 1 & 3")
    parser.add_argument("--output-dir", default="./vaxscope_results")
    parser.add_argument("--openai-key", default=None)
    parser.add_argument("--deepseek-key", default=None)
    parser.add_argument("--no-report", action="store_true",
                        help="Skip PDF report generation")
    parser.add_argument("--skip", nargs="+", default=[], metavar="TARGET",
                        help="Skip stages: ml, feature_analysis, shap, permutation, "
                             "interpretation, report. Or methods: louvain, hierarchical, gmm, density.")
    args = parser.parse_args()

    # Load data
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] File not found: {data_path}")
        sys.exit(1)
    df = pd.read_csv(data_path)
    logger.info("Loaded data: %s (%d samples × %d columns)", data_path.name, *df.shape)

    # Resolve columns
    exclude = list(args.grouping_cols)
    if args.outcome_col:
        exclude.append(args.outcome_col)
    if args.treatment_col:
        exclude.append(args.treatment_col)
    features = get_feature_columns(df, args.features, exclude)
    grouping = [c for c in args.grouping_cols if c in df.columns]
    n_features = len(features)

    outcome_col = args.outcome_col if args.outcome_col in df.columns else None
    treatment_col = args.treatment_col if args.treatment_col in df.columns else None

    keep_cols = features + grouping
    if outcome_col:
        keep_cols.append(outcome_col)
    if treatment_col and treatment_col not in keep_cols:
        keep_cols.append(treatment_col)
    df = df[[c for c in keep_cols if c in df.columns]]
    print(f"\n  Dataset: {df.shape[0]} samples × {n_features} features")

    # LLM config
    if args.deepseek_key:
        llm = LLMConfig(provider="deepseek", api_key=args.deepseek_key,
                        api_base_url="https://api.deepseek.com/v1")
    elif args.openai_key:
        llm = LLMConfig(provider="openai", api_key=args.openai_key)
    else:
        llm = LLMConfig(provider="openai", api_key=None)

    # Build config
    config = VaxScopeConfig(llm=llm)
    config.preprocessing.selected_columns = keep_cols
    config.preprocessing.grouping_variables = grouping
    config.preprocessing.methods = ["knn_impute", "scale", "center"]
    config.reduction.method = "tsne"
    config.reduction.perplexity = min(30.0, max(5.0, len(df) / 5))
    config.reduction.max_iter = 700
    config.clustering.method = "auto"
    config.clustering.target_clusters_range = [3, 6]
    config.clustering.stability_n_bootstrap = 30
    config.evaluation.pick_best_method = "overall"
    config.selection.packages = ["random_forest", "gradient_boosting"]
    config.selection.cv_folds = 5
    config.selection.use_cv = True
    config.selection.bootstrap_ci = True
    config.selection.bootstrap_n = 1000
    config.feature_analysis.run_statistical_tests = True
    config.feature_analysis.run_shap = True
    config.feature_analysis.top_n_features = 15
    config.feature_analysis.run_permutation_test = True
    config.feature_analysis.permutation_n = 500
    config.panel_discovery.max_panel_size = 5
    config.panel_discovery.min_panel_size = 2
    config.panel_discovery.stability_threshold = 0.6
    config.panel_discovery.stability_n_iter = 100
    config.panel_discovery.bootstrap_n = 1000
    config.threshold.method = "youden"
    config.threshold.generate_signature_card = True
    config.cop.run_mediation = True
    config.cop.mediation_bootstrap_n = 500
    config.report.title = f"VaxScope Analysis — {data_path.stem}"
    config.report.institution = "VaxScope"
    config.report.include_llm_interpretation = bool(args.openai_key or args.deepseek_key)

    # Apply --skip
    METHODS = {"louvain", "hierarchical", "gmm", "density", "dbscan"}
    ALIASES = {"llm": "interpretation", "pdf": "report", "dbscan": "density"}
    skips = {ALIASES.get(s, s) for s in args.skip}
    for m in METHODS & skips:
        if m in config.clustering.auto_methods:
            config.clustering.auto_methods.remove(m)
    if "shap" in skips:
        config.feature_analysis.run_shap = False
    if "permutation" in skips:
        config.feature_analysis.run_permutation_test = False

    skip_ml = "ml" in skips
    skip_fa = "feature_analysis" in skips
    skip_interp = "interpretation" in skips
    skip_report = "report" in skips
    run_interp = bool(args.openai_key or args.deepseek_key) and not skip_interp
    generate_pdf = not args.no_report and not skip_report

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = VaxScopePipeline(config=config, verbose=True)
    result = pipeline.run(
        df,
        run_ml=not skip_ml,
        run_feature_analysis=not skip_fa,
        run_interpretation=run_interp,
        generate_report=generate_pdf,
        report_output_dir=str(output_dir) if generate_pdf else None,
        outcome_column=outcome_col,
        treatment_column=treatment_col,
    )

    # Print results
    print_clustering(result)
    print_feature_analysis(result)
    print_outcome_analysis(result)
    print_biomarker_panel(result, n_features)
    print_signature_card(result)
    print_cop(result)

    if result.warnings:
        sec("Pipeline Warnings")
        for w in result.warnings:
            print(f"  {w}")

    if result.llm_interpretation:
        sec("LLM Interpretation")
        print(result.llm_interpretation)

    # Save plots
    try:
        from vaxscope.visualization import VisualizationEngine
        viz = VisualizationEngine(config=config.visualization)
        plots = viz.generate_all(result, output_dir=str(output_dir))
        if plots:
            print(f"\nPlots saved to: {output_dir}/")
            for name, path in plots.items():
                print(f"  {name}: {path}")
    except Exception as exc:
        logger.warning("Visualization error: %s", exc)

    print(f"\n[Done] Results in: {output_dir}\n")


if __name__ == "__main__":
    main()
