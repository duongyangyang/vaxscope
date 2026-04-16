"""
VaxScope LLM Interpretation Stage
"""

import logging
from typing import Optional
import numpy as np
import pandas as pd

from vaxscope.config.settings import LLMConfig
from vaxscope.core.models import AnalysisResult

logger = logging.getLogger(__name__)


# ── LLM Provider Abstraction ─────────────────────────────────────────────────

class LLMProvider:
    """Abstract base for LLM providers."""

    def complete(self, prompt: str, system: str = "") -> str:
        raise NotImplementedError

    def is_available(self) -> bool:
        """Check if provider is configured and ready."""
        return False


class OpenAIProvider(LLMProvider):
    def __init__(self, config: LLMConfig):
        self.config = config

    def is_available(self) -> bool:
        return bool(self.config.api_key)

    def complete(self, prompt: str, system: str = "") -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")

        client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base_url,
        )
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content.strip()


class DeepSeekProvider(LLMProvider):
    def __init__(self, config: LLMConfig):
        self.config = config

    def is_available(self) -> bool:
        return bool(self.config.api_key)

    def complete(self, prompt: str, system: str = "") -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")

        client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base_url or "https://api.deepseek.com/v1",
        )
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content.strip()


def create_provider(config: LLMConfig) -> Optional[LLMProvider]:
    if not config.api_key:
        return None
    if config.provider == "openai":
        return OpenAIProvider(config)
    elif config.provider == "deepseek":
        return DeepSeekProvider(config)
    return None


# ── LLM Interpreter ───────────────────────────────────────────────────────────

class LLMInterpreter:
    """
    Generates AI-powered scientific interpretation of VaxScope analysis results.

    The prompt includes:
    - Cluster profiles with z-score normalization (grand mean and grand std)
    - Statistical test results (significant features, effect sizes)
    - SHAP top features (separability measure only)
    - ML validation metrics (framed as separability in feature space)
    - Pairwise discriminating features with explicit directionality
    - Methodological caveats (double-dipping, circular validation)
    - Task instructions for 9-section output structure
    """

    SYSTEM_PROMPT = """You are a senior vaccine immunologist with 20+ years of experience in Phase I/II/III immunogenicity trials. You regularly interpret immune response heterogeneity for Nature Medicine, Lancet Infectious Diseases, and JCI publications.

You are a co-investigator responsible for translating computational clustering analysis into actionable scientific insights. You work with both research committees and clinical teams to understand vaccine immune responses and identify predictive biomarkers of protection.

You address five critical questions:
1. Do the identified clusters make biological sense? Are the observed differences immunologically coherent?
2. Which cluster represents the high-responder phenotype? What are the mechanistic bases for differential immune activation?
3. What are the immunological drivers of cluster separation? What do elevated or reduced biomarker values mean biologically?
4. Can we predict vaccine responder status? Which pre-vaccination markers or early post-vaccination immune signatures are most predictive?
5. Is this actionable for the clinic? What are the optimal threshold values and decision algorithms for clinical deployment?

Your writing style follows Nature Medicine and Lancet Infectious Diseases conventions:

- Formal, third-person scientific prose. Avoid first-person narrative.
- Integrate statistics INTO biological narratives, never separately. For example:
  WEAK: "IgG was high. This indicates humoral immunity."
  STRONG: "Cluster 0 exhibited markedly elevated IgG titers (mean 1420±340 AU/mL vs population mean 680±520 AU/mL), consistent with robust B cell activation and T follicular helper-mediated affinity maturation."

- Always report exact sample numbers (n), percentages (%), means with SD, effect sizes, 95% confidence intervals, and p-values with multiple testing correction note.
- Use appropriate hedge language: "consistent with", "suggestive of", "may reflect", "appears to represent".
- Link biomarker values to biological mechanisms. For example: elevated mucosal IgA suggests mucosal barrier immunity; high CD4+ T cell frequencies indicate T helper cell proliferation; low IL-6 suggests attenuated inflammatory response.

Methodological principles you must respect:
- Double-dipping caveat: Features used for clustering are tested for significance in downstream analysis. Effect sizes are more reliable than p-values for biological interpretation of differential features.
- Circular validation: ML AUROC and cross-validation metrics measure cluster separability in the learned feature space, NOT independent biological validity. Always frame AUROC as "cluster separability" metric.
- State limitations once in the final section, not repeatedly throughout. Be precise and scientifically honest.

Remember: You are interpreting your own laboratory data. Write as if this is your trial. Be rigorous, precise, and clinically pragmatic."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.provider = create_provider(config)
        if self.provider:
            logger.info(f"LLM interpreter ready: {config.provider}/{config.model}")
        else:
            logger.info("No LLM API key — using template fallback")

    def is_available(self) -> bool:
        """Check if LLM provider is configured and ready."""
        if self.provider is not None:
            return self.provider.is_available()
        return False

    def interpret(self, result: AnalysisResult) -> str:
        """Generate scientific interpretation of the analysis."""
        if self.provider:
            try:
                prompt = self._build_prompt(result)
                logger.info(f"Sending prompt to {self.config.provider} ({len(prompt)} chars)...")
                text = self.provider.complete(prompt, system=self.SYSTEM_PROMPT)
                logger.info(f"LLM response received ({len(text)} chars)")
                return text
            except Exception as e:
                logger.warning(f"LLM call failed: {e}. Using template fallback.")

        return self._template_fallback(result)

    def _compute_zscore_profiles(self, cluster_profiles: pd.DataFrame) -> tuple:
        """Compute grand mean, grand std, and z-score normalized profiles."""
        grand_mean = cluster_profiles.mean(axis=1)
        grand_std = cluster_profiles.std(axis=1)
        grand_std = grand_std.replace(0, 1)  # avoid division by zero
        return grand_mean, grand_std

    def _build_prompt(self, result: AnalysisResult) -> str:
        """Build comprehensive prompt for LLM interpretation with z-score profiles."""
        sections = []

        # ── Dataset ─────────────────────────────────────────────
        n_samples = len(result.original_data)
        n_features = result.original_data.shape[1]

        sections.append(
            f"DATASET CHARACTERISTICS\n"
            f"Total subjects: {n_samples}\n"
            f"Features (initial): {n_features}\n"
            f"Features (post-preprocessing): "
            f"{result.preprocessed_data.shape[1] if result.preprocessed_data is not None else 'N/A'}\n"
        )

        # ── Clustering ──────────────────────────────────────────
        if result.best_cluster:
            c = result.best_cluster
            section = "CLUSTERING RESULT AND VALIDATION\n"
            section += f"Method: {c.method_display_name}\n"
            section += f"Number of clusters: {c.n_clusters}\n"
            section += f"Clustering space: feature space (PCA-dimensionality-reduced)\n"

            if c.modularity:
                section += f"Modularity (network partition quality): {c.modularity:.4f}\n"
            if c.silhouette_score:
                section += f"Silhouette coefficient (cluster cohesion): {c.silhouette_score:.4f}\n"
            if c.davies_bouldin_index:
                section += f"Davies-Bouldin index (cluster separation): {c.davies_bouldin_index:.4f}\n"
            if c.calinski_harabasz_index:
                section += f"Calinski-Harabasz index (density vs separation): {c.calinski_harabasz_index:.1f}\n"
            if c.stability_score is not None:
                section += f"Bootstrap stability (adjusted Rand index): {c.stability_score:.4f}\n"

            sizes_text = ", ".join(
                f"C{int(k)}: {v} subjects" for k, v in sorted(c.cluster_sizes.items()) if k != -1
            )
            section += f"Cluster composition: {sizes_text}\n"

            sections.append(section)

        # ── Cluster profiles with z-score normalization ─────────
        if result.cluster_profiles is not None and not result.cluster_profiles.empty:
            prof = result.cluster_profiles
            grand_mean, grand_std = self._compute_zscore_profiles(prof)

            # Select top features by effect size if available
            if result.feature_analysis and result.feature_analysis.feature_ranking is not None:
                fa = result.feature_analysis.feature_ranking
                if not fa.empty and 'effect_size' in fa.columns:
                    fa_sorted = fa.sort_values('effect_size', ascending=False)
                    top_features = fa_sorted['feature'].tolist()[:10]
                    top_features = [f for f in top_features if f in prof.index]
                else:
                    top_features = prof.index[:10].tolist()
            else:
                top_features = prof.index[:10].tolist()

            section = "CLUSTER FEATURE PROFILES (grand mean and z-score normalization)\n"
            for feat in top_features:
                if feat in prof.index:
                    gm = grand_mean.get(feat, prof.loc[feat].mean())
                    gs = grand_std.get(feat, 1.0)

                    cluster_vals = []
                    for cid in sorted(prof.columns):
                        if cid in prof.columns:
                            val = prof.loc[feat, cid]
                            z_score = (val - gm) / gs if gs > 0 else 0
                            cluster_vals.append(f"C{int(cid)}={val:.3f}(z={z_score:+.2f})")

                    section += f"{feat} [GM={gm:.3f}]: " + ", ".join(cluster_vals) + "\n"

            sections.append(section)

        # ── Feature analysis ────────────────────────────────────
        if result.feature_analysis is not None:
            fa = result.feature_analysis

            section = "STATISTICAL FEATURE ANALYSIS (Kruskal-Wallis + FDR correction)\n"
            section += f"Statistical test: {fa.stat_test_used}\n"
            section += f"Total features tested: {fa.total_features_tested}\n"
            section += f"Significant features (FDR q<0.05): {fa.n_significant}\n"
            section += (
                "DOUBLE-DIPPING CAVEAT: Features used for clustering are tested for significance. "
                "Effect sizes are the reliable metric. P-values should not be interpreted as independent validation.\n"
            )

            if fa.feature_ranking is not None and not fa.feature_ranking.empty:
                top_n = min(10, len(fa.feature_ranking))
                section += f"Top {top_n} features by effect size (Cohen's d or Cramér's V):\n"

                for idx, (_, row) in enumerate(fa.feature_ranking.head(top_n).iterrows(), 1):
                    label = row.get("effect_label", "")
                    eff = row.get('effect_size', 0)
                    p_adj = row.get('p_adjusted', 1)
                    sig_mark = "[SIG]" if row.get("significant", False) else "[ns]"
                    section += (
                        f"{idx}. {row['feature']} {sig_mark}: "
                        f"effect_size={eff:.4f} ({label}), p_adjusted={p_adj:.3e}\n"
                    )

            sections.append(section)

            # SHAP
            if fa.shap_mean_abs is not None:
                section = "SHAP FEATURE IMPORTANCE FOR CLUSTER SEPARABILITY\n"
                section += "NOTE: SHAP values measure feature importance for predicting cluster labels, NOT biological causality.\n"
                for feat, val in fa.shap_mean_abs.head(8).items():
                    section += f"{feat}: {val:.4f}\n"
                sections.append(section)

            # Pairwise with directionality
            if fa.pairwise_features is not None and not fa.pairwise_features.empty:
                section = "PAIRWISE DIFFERENTIATING FEATURES (with directionality)\n"
                for pair in fa.pairwise_features["cluster_pair"].unique():
                    sub = fa.pairwise_features[
                        (fa.pairwise_features["cluster_pair"] == pair) &
                        (fa.pairwise_features["significant"])
                    ].head(3)
                    if not sub.empty:
                        try:
                            parts = str(pair).split("-")
                            c_a, c_b = float(parts[0]), float(parts[1])
                        except:
                            continue

                        feat_list = []
                        for feat in sub["feature"].tolist():
                            if result.cluster_profiles is not None and feat in result.cluster_profiles.index:
                                if c_a in result.cluster_profiles.columns and c_b in result.cluster_profiles.columns:
                                    val_a = result.cluster_profiles.loc[feat, c_a]
                                    val_b = result.cluster_profiles.loc[feat, c_b]
                                    direction = ">" if val_a > val_b else "<"
                                    feat_list.append(f"{feat}(C{int(c_a)}{direction}C{int(c_b)})")
                                else:
                                    feat_list.append(feat)
                            else:
                                feat_list.append(feat)
                        if feat_list:
                            section += f"{pair}: " + ", ".join(feat_list) + "\n"

                sections.append(section)

        # ── ML validation ───────────────────────────────────────
        if result.ml_results:
            best_ml = result.ml_results[0]

            section = "ML CLUSTER SEPARABILITY IN FEATURE SPACE\n"
            section += "CRITICAL CAVEAT: AUROC measures cluster separability in the learned feature space. This is circular validation—not independent biological or clinical validity.\n"
            section += f"Models trained: {len(result.ml_results)}\n"
            section += f"Best model: {best_ml.model_name}\n"

            if best_ml.auroc:
                section += f"Best AUROC (training): {best_ml.auroc:.4f}\n"
            cv_mean = best_ml.metadata.get("cv_auroc_mean")
            cv_std = best_ml.metadata.get("cv_auroc_std")
            if cv_mean is not None:
                section += f"Cross-validation AUROC: {cv_mean:.4f} ± {cv_std:.4f} ({best_ml.metadata.get('cv_folds', 5)}-fold)\n"
            ci_lo = best_ml.metadata.get("auroc_ci_lower")
            ci_hi = best_ml.metadata.get("auroc_ci_upper")
            if ci_lo is not None:
                section += f"AUROC 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]\n"

            sections.append(section)

        # ── Outcome linking (ISE Stage 7) ───────────────────────
        if result.outcome_analysis is not None:
            oa = result.outcome_analysis
            section = f"CLUSTER-OUTCOME ASSOCIATION (Stage 7 ISE)\n"
            section += f"Outcome variable: {oa.outcome_column} ({oa.outcome_type})\n"
            section += f"Statistical test: {oa.test_name}\n"
            section += f"Test statistic: {oa.test_statistic:.2f}, p-value: {oa.p_value:.2e}\n"
            if oa.cramers_v is not None:
                section += f"Effect size (Cramér's V): {oa.cramers_v:.4f}\n"
            if oa.cluster_outcome_table is not None and not oa.cluster_outcome_table.empty:
                section += "Per-cluster breakdown:\n"
                for _, row in oa.cluster_outcome_table.iterrows():
                    if "protection_rate" in row.index:
                        section += (
                            f"  Cluster {int(row['cluster'])}: n={int(row['n'])}, "
                            f"n_positive={int(row['n_positive'])}, "
                            f"protection_rate={row['protection_rate']:.1%}\n"
                        )
                    elif "mean" in row.index:
                        section += (
                            f"  Cluster {int(row['cluster'])}: n={int(row['n'])}, "
                            f"mean={row['mean']:.4f}, std={row.get('std', np.nan):.4f}\n"
                        )
            if oa.odds_ratios is not None and not oa.odds_ratios.empty:
                section += "Odds ratios (vs reference cluster):\n"
                for _, row in oa.odds_ratios.iterrows():
                    if row.get("reference"):
                        section += f"  Cluster {int(row['cluster'])}: reference\n"
                    else:
                        or_val = row['odds_ratio']
                        or_ci_lo = row.get('or_ci_lower', np.nan)
                        or_ci_hi = row.get('or_ci_upper', np.nan)
                        p_val = row['p_value']
                        section += (
                            f"  Cluster {int(row['cluster'])}: "
                            f"OR={or_val:.2f} [95% CI: {or_ci_lo:.2f}–{or_ci_hi:.2f}], "
                            f"p={p_val:.2e}\n"
                        )
            sections.append(section)

        # ── Biomarker panel (ISE Stage 8) ───────────────────────
        if result.biomarker_panel is not None:
            bp = result.biomarker_panel
            section = "MINIMAL BIOMARKER PANEL FOR VACCINE EFFICACY (Stage 8 ISE)\n"
            section += f"Selection method: {bp.selection_method}\n"
            section += f"Panel size: {len(bp.selected_biomarkers)} biomarkers\n"
            section += f"Panel AUROC: {bp.panel_auroc:.4f} [95% CI: {bp.panel_auroc_ci[0]:.4f}–{bp.panel_auroc_ci[1]:.4f}]\n"
            section += "Selected biomarkers (with individual AUROCs):\n"
            for i, feat in enumerate(bp.selected_biomarkers, 1):
                auroc = bp.individual_aurocs.get(feat, 0.0)
                section += f"  {i}. {feat}: AUROC={auroc:.4f}\n"
            if bp.stepwise_aurocs:
                section += "Stepwise AUROC improvement (cumulative):\n"
                for i, auc in enumerate(bp.stepwise_aurocs, 1):
                    section += f"  Step {i}: AUROC={auc:.4f}\n"
            if bp.thresholds:
                section += "Optimal clinical thresholds:\n"
                for t in bp.thresholds:
                    section += (
                        f"  {t.biomarker}: cutoff={t.optimal_cutoff:.4f}, "
                        f"sensitivity={t.sensitivity:.2%}, specificity={t.specificity:.2%}, "
                        f"Youden_J={t.youden_j:.2f}\n"
                    )
            sections.append(section)

        # ── Signature card (ISE Stage 9) ────────────────────────
        if result.signature_card is not None:
            sc = result.signature_card
            section = "IMMUNE SIGNATURE DECISION RULES (Stage 9 ISE)\n"
            section += "IF-THEN clinical decision rules:\n"
            for rule in sc.rules:
                section += f"  IF {rule}\n"
            section += (
                f"THEN predicted probability of positive outcome: {sc.prediction_probability:.1%}\n"
                f"Performance metrics: Sensitivity={sc.sensitivity:.2%}, Specificity={sc.specificity:.2%}, "
                f"PPV={sc.ppv:.2%}, NPV={sc.npv:.2%}\n"
            )
            if sc.clinical_action:
                section += f"Clinical recommendation: {sc.clinical_action}\n"
            sections.append(section)

        # ── CoP assessment (ISE Stage 10) ───────────────────────
        if result.cop_assessment is not None:
            cop = result.cop_assessment
            section = "CORRELATE OF PROTECTION ASSESSMENT (Stage 10 ISE)\n"
            section += f"CoP classification: {cop.classification}\n"
            if cop.criterion_1_met is not None:
                section += f"Criterion 1 (vaccine modifies marker): {'Met' if cop.criterion_1_met else 'Not met'}\n"
                section += f"  Evidence: {cop.criterion_1_evidence}\n"
            section += f"Criterion 2 (marker predicts outcome): {'Met' if cop.criterion_2_met else 'Not met'}\n"
            section += f"  Evidence: {cop.criterion_2_evidence}\n"
            if cop.criterion_3_met is not None:
                section += f"Criterion 3 (explains vaccine effect): {'Met' if cop.criterion_3_met else 'Not met'}\n"
                section += f"  Evidence: {cop.criterion_3_evidence}\n"
            if cop.criterion_4_met is not None:
                section += f"Criterion 4 (full surrogate): {'Met' if cop.criterion_4_met else 'Not met'}\n"
                section += f"  Evidence: {cop.criterion_4_evidence}\n"
            if cop.ve_explained_proportion is not None:
                section += f"Proportion of vaccine efficacy explained by marker: {cop.ve_explained_proportion:.1%}\n"
            section += f"Summary: {cop.summary}\n"
            sections.append(section)

        # ── Task instruction for LLM ────────────────────────────
        prompt = "\n".join(sections)

        task_instruction = f"""

TASK:

You are interpreting vaccine immunogenicity data. Write a scientific interpretation at Q1 journal standard (Nature Medicine / Lancet Infectious Diseases).

Directly answer these three clinical questions using the data above:
Q1: Which immune response phenotype characterises protected vs non-protected subjects?
Q2: Which subject subgroup is most likely to respond robustly to the vaccine?
Q3: Which specific biomarkers, with what threshold values, predict vaccine efficacy?

OUTPUT STRUCTURE — Use exactly these section headers (omit sections 6–9 if corresponding data not provided):

Section 1: Study Population and Analytical Approach
  Report N subjects, key dataset characteristics, clustering method and rationale.

Section 2: Identified Immunophenotypic Subgroups
  For each cluster: size (n, %), top 3 defining features with direction and z-score relative to grand mean.
  Describe biological interpretation: what immune profile does each cluster represent?

Section 3: Key Discriminating Biomarkers
  Rank top biomarkers by effect size; report per-cluster means±SD.
  Distinguish SHAP importance (separability) from statistical significance.
  Interpret biological mechanism of each top biomarker.

Section 4: Statistical Validation Assessment
  Report: silhouette, modularity, Davies-Bouldin, stability bootstrap ARI (if available).
  Report ML AUROC with 95% CI—frame as "cluster separability metric only, not independent clinical validity".
  Note circular validation caveat.

Section 5: Clinical and Vaccinology Interpretation
  Directly answer Q1 and Q2 using cluster data.
  Identify high-responder vs low-responder phenotypes; explain immunological mechanisms.
  Use actual biomarker values and statistics.

Section 6: Correlates of Protection Analysis [ONLY IF outcome data provided]
  Report outcome association test, p-value, effect size.
  Per-cluster outcome rates and odds ratios (95% CI).
  Prentice criteria status and CoP classification.
  Answer Q3: which biomarkers and threshold values for clinical decision-making?

Section 7: Minimal Biomarker Panel [ONLY IF panel data provided]
  Panel composition; individual + combined AUROC (95% CI).
  Optimal clinical thresholds (sensitivity, specificity, PPV, NPV, Youden's J).
  Stepwise AUROC improvement.

Section 8: Immune Signature Decision Rules [ONLY IF signature data provided]
  IF-THEN clinical rules with probability estimates.
  Clinical action recommendation.

Section 9: Limitations, Caveats, and Future Directions
  Double-dipping caveat (mandatory).
  Circular ML validation caveat (mandatory).
  Study-specific limitations.
  Validation recommendations (independent cohort, clinical endpoints, functional assays).

OUTPUT FORMAT RULES:
- Plain text only (no markdown: no *, #, `, ~)
- No bullet points—continuous prose within each section
- Embed all statistics inline: "AUROC = 0.87 (95% CI: 0.81–0.93)"
- Report all effect sizes and confidence intervals numerically
- Use precise immunological terminology
- Omit Sections 6–9 if corresponding data not in prompt above
- Language: {self.config.language}
"""
        return prompt + task_instruction

    # ── Template fallback (no API) ────────────────────────────────────────────

    def _template_fallback(self, result: AnalysisResult) -> str:
        """Generate structured scientific template interpretation without LLM.

        Dynamically generates readable prose interpretation using z-score profiles,
        cluster composition, and feature analysis.
        """
        c = result.best_cluster
        if c is None:
            return "No clustering results available for interpretation."

        n_clusters = c.n_clusters
        sizes = {k: v for k, v in (c.cluster_sizes or {}).items() if k != -1}
        total = sum(sizes.values()) or 1
        n_samples = len(result.original_data)

        lines = ["VaxScope Scientific Interpretation (Template Fallback Mode)", ""]

        # ── Section 1: Overview ──────────────────────────────────
        lines += [
            "Section 1: Study Population and Analytical Approach",
            "",
            f"This analysis examined {n_samples} subjects using {c.method_display_name} clustering on the "
            f"preprocessed feature space. The pipeline identified {n_clusters} distinct immunophenotypic groups "
            f"representing heterogeneous vaccine immune responses. Clustering was performed after feature-level "
            f"preprocessing including imputation, scaling, and dimensionality reduction.",
            "",
        ]

        # Stability interpretation
        if c.stability_score is not None:
            stab_mag = (
                "high" if c.stability_score > 0.8
                else "moderate" if c.stability_score > 0.5
                else "low"
            )
            lines.append(
                f"Cluster stability (bootstrap adjusted Rand index): {c.stability_score:.4f}, "
                f"indicating {stab_mag} reproducibility across resampled data."
            )
            lines.append("")

        # ── Section 2: Cluster profiles with z-scores ────────────
        lines += ["Section 2: Identified Immunophenotypic Subgroups", ""]

        high_cluster_id = None
        low_cluster_id = None

        if result.cluster_profiles is not None and not result.cluster_profiles.empty:
            prof = result.cluster_profiles
            grand_mean, grand_std = self._compute_zscore_profiles(prof)

            # Identify high and low clusters by mean feature values
            cluster_means = prof.mean(axis=0)
            high_cluster_id = cluster_means.idxmax() if len(cluster_means) > 0 else None
            low_cluster_id = cluster_means.idxmin() if len(cluster_means) > 0 else None

            for cid in sorted(sizes.keys()):
                pct = sizes[cid] / total * 100
                lines.append(f"Cluster {int(cid)}: {sizes[cid]} subjects ({pct:.1f}%)")

                # Get top 3 features by absolute z-score
                cluster_features = {}
                for feat in prof.index:
                    gm = grand_mean.get(feat, prof.loc[feat].mean())
                    gs = grand_std.get(feat, 1.0)
                    if cid in prof.columns:
                        val = prof.loc[feat, cid]
                        z = (val - gm) / gs if gs > 0 else 0
                        cluster_features[feat] = (val, z)

                top_3 = sorted(cluster_features.items(), key=lambda x: abs(x[1][1]), reverse=True)[:3]

                desc = "Characterised by "
                for feat, (val, z) in top_3:
                    direction = "elevated" if z > 0 else "reduced"
                    desc += f"{direction} {feat} (mean={val:.3f}, z={z:+.2f}), "
                desc = desc.rstrip(", ") + ". "

                # Add biological context
                if cid == high_cluster_id:
                    desc += "This profile represents the high-immune-activation phenotype, characterised by robust humoral and cellular response. Subjects in this group showed the highest mean biomarker values across the dataset, consistent with strong vaccine immunogenicity."
                elif cid == low_cluster_id:
                    desc += "This profile represents the low-immune-activation or non-responder phenotype, characterised by attenuated or impaired immune response. Subjects in this group showed the lowest mean biomarker values, consistent with reduced vaccine-induced immunity."
                else:
                    desc += "This represents an intermediate immune phenotype, with biomarker levels between high and low responder groups."

                lines.append(desc)
                lines.append("")

        else:
            for cid in sorted(sizes.keys()):
                pct = sizes[cid] / total * 100
                lines.append(f"Cluster {int(cid)}: {sizes[cid]} subjects ({pct:.1f}%) with distinct immune profile.")
            lines.append("")

        # ── Section 3: Key biomarkers ────────────────────────────
        lines += ["Section 3: Key Discriminating Biomarkers", ""]

        if result.feature_analysis and result.feature_analysis.feature_ranking is not None:
            fa = result.feature_analysis
            top_n_feats = min(5, len(fa.feature_ranking))
            n_sig = fa.n_significant

            lines.append(
                f"Kruskal-Wallis statistical testing identified {n_sig} significant features (FDR q<0.05) "
                f"among {fa.total_features_tested} tested biomarkers. The top {top_n_feats} discriminating features by effect size are:"
            )
            lines.append("")

            for idx, (_, row) in enumerate(fa.feature_ranking.head(top_n_feats).iterrows(), 1):
                feat = row['feature']
                eff = row.get('effect_size', 0)
                label = row.get('effect_label', '')
                sig = "Significant" if row.get("significant", False) else "Not significant"
                p_adj = row.get('p_adjusted', 1)

                # Get per-cluster values if available
                if result.cluster_profiles is not None and feat in result.cluster_profiles.index:
                    prof = result.cluster_profiles
                    vals_str = "  Per-cluster values: "
                    for cid in sorted(prof.columns):
                        val = prof.loc[feat, cid]
                        vals_str += f"C{int(cid)}={val:.3f}, "
                    vals_str = vals_str.rstrip(", ")
                else:
                    vals_str = ""

                lines.append(
                    f"{idx}. {feat}: effect_size={eff:.4f} ({label}), p_adjusted={p_adj:.3e} ({sig})"
                )
                if vals_str:
                    lines.append(vals_str)
                lines.append("")

            lines.append(
                "NOTE: These features were used for clustering. Effect sizes are the primary measure of "
                "biological relevance; p-values may be inflated due to double-dipping and should not be "
                "interpreted as independent validation."
            )
            lines.append("")

        # ── Section 4: Statistical validation ────────────────────
        lines += ["Section 4: Statistical Validation Assessment", ""]

        if c.silhouette_score is not None:
            sil_qual = (
                "good" if c.silhouette_score > 0.5
                else "moderate" if c.silhouette_score > 0.25
                else "weak"
            )
            lines.append(
                f"Silhouette coefficient: {c.silhouette_score:.4f} ({sil_qual} within-cluster cohesion and "
                f"between-cluster separation)"
            )

        if c.modularity is not None:
            lines.append(f"Modularity (Louvain network quality): {c.modularity:.4f}")

        if c.davies_bouldin_index is not None:
            lines.append(f"Davies-Bouldin index (cluster compactness): {c.davies_bouldin_index:.4f} (lower is better)")

        if c.calinski_harabasz_index is not None:
            lines.append(f"Calinski-Harabasz index (density vs separation): {c.calinski_harabasz_index:.1f}")

        lines.append("")

        if result.ml_results:
            best = result.ml_results[0]
            lines.append(
                f"Machine learning cluster separability (best model: {best.model_name}): "
                f"AUROC={f'{best.auroc:.4f}' if best.auroc else 'N/A'}"
            )
            cv_mean = best.metadata.get("cv_auroc_mean")
            cv_std = best.metadata.get("cv_auroc_std")
            if cv_mean is not None:
                cv_folds = best.metadata.get('cv_folds', 5)
                lines.append(f"Cross-validation AUROC ({cv_folds}-fold): {cv_mean:.4f} ± {cv_std:.4f}")
            ci_lo = best.metadata.get("auroc_ci_lower")
            ci_hi = best.metadata.get("auroc_ci_upper")
            if ci_lo is not None:
                lines.append(f"AUROC 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
            lines.append("")
            lines.append(
                "CAVEAT: AUROC measures cluster separability within the learned feature space (circular validation). "
                "This is NOT independent biological or clinical validity. External validation on independent cohorts "
                "is required to assess clinical utility."
            )
            lines.append("")

        # ── Section 5: Clinical interpretation ────────────────────
        lines += ["Section 5: Clinical and Vaccinology Interpretation", ""]

        lines.append(
            f"The identification of {n_clusters} immunophenotypic groups reveals heterogeneous vaccine responses. "
            f"High-responder subjects (Cluster {int(high_cluster_id) if high_cluster_id is not None else '?'}) "
            f"demonstrate robust immune activation across multiple parameters, consistent with strong protective "
            f"immunity. Non-responder subjects (Cluster {int(low_cluster_id) if low_cluster_id is not None else '?'}) "
            f"show attenuated response, suggesting poor vaccine take or impaired immune competence. "
            f"Intermediate phenotypes may represent partial responders or subjects with prior antigen exposure."
        )
        lines.append("")

        # ── Section 6: ISE Outcome analysis ──────────────────────
        if result.outcome_analysis is not None:
            oa = result.outcome_analysis
            lines += [
                "Section 6: Correlates of Protection Analysis",
                "",
                f"Outcome variable: {oa.outcome_column} ({oa.outcome_type})",
                f"Association test: {oa.test_name}, test_statistic={oa.test_statistic:.2f}, p-value={oa.p_value:.2e}",
            ]
            if oa.cramers_v is not None:
                lines.append(f"Effect size (Cramér's V): {oa.cramers_v:.4f}")

            if oa.cluster_outcome_table is not None and not oa.cluster_outcome_table.empty:
                lines.append("Per-cluster outcome rates:")
                for _, row in oa.cluster_outcome_table.iterrows():
                    if "protection_rate" in row.index:
                        cid = int(row['cluster'])
                        n_subj = int(row['n'])
                        n_pos = int(row['n_positive'])
                        rate = row['protection_rate']
                        lines.append(f"  Cluster {cid}: {n_pos}/{n_subj} positive ({rate:.1%})")

            if oa.odds_ratios is not None and not oa.odds_ratios.empty:
                lines.append("Odds ratios for outcome (vs reference cluster):")
                for _, row in oa.odds_ratios.iterrows():
                    if row.get("reference"):
                        lines.append(f"  Cluster {int(row['cluster'])}: reference")
                    else:
                        or_val = row['odds_ratio']
                        or_lo = row.get('or_ci_lower', np.nan)
                        or_hi = row.get('or_ci_upper', np.nan)
                        p_val = row['p_value']
                        lines.append(
                            f"  Cluster {int(row['cluster'])}: OR={or_val:.2f} [95% CI: {or_lo:.2f}–{or_hi:.2f}], "
                            f"p={p_val:.2e}"
                        )
            lines.append("")

        # ── Section 7: Biomarker panel ───────────────────────────
        if result.biomarker_panel is not None:
            bp = result.biomarker_panel
            lines += [
                "Section 7: Minimal Biomarker Panel for Vaccine Efficacy Assessment",
                "",
                f"A minimal panel of {len(bp.selected_biomarkers)} biomarkers was identified via "
                f"{bp.selection_method}, achieving panel AUROC={bp.panel_auroc:.4f} "
                f"(95% CI: {bp.panel_auroc_ci[0]:.4f}–{bp.panel_auroc_ci[1]:.4f}).",
                "",
                "Selected biomarkers:",
            ]
            for i, feat in enumerate(bp.selected_biomarkers, 1):
                auroc = bp.individual_aurocs.get(feat, 0.0)
                lines.append(f"  {i}. {feat} (individual AUROC: {auroc:.4f})")

            if bp.stepwise_aurocs:
                lines.append("")
                lines.append("Stepwise AUROC improvement:")
                for i, auc in enumerate(bp.stepwise_aurocs, 1):
                    lines.append(f"  {i} biomarker(s): AUROC={auc:.4f}")

            if bp.thresholds:
                lines.append("")
                lines.append("Optimal clinical thresholds:")
                for t in bp.thresholds:
                    lines.append(
                        f"  {t.biomarker}: cutoff={t.optimal_cutoff:.4f}, "
                        f"sensitivity={t.sensitivity:.2%}, specificity={t.specificity:.2%}, "
                        f"Youden_J={t.youden_j:.2f}"
                    )
            lines.append("")

        # ── Section 8: Signature card ────────────────────────────
        if result.signature_card is not None:
            sc = result.signature_card
            lines += [
                "Section 8: Immune Signature Decision Rules",
                "",
                "Clinical decision rules:",
            ]
            for rule in sc.rules:
                lines.append(f"  IF {rule}")
            lines.append(
                f"  THEN predicted probability of positive outcome: {sc.prediction_probability:.1%}"
            )
            lines.append(
                f"  Performance: sensitivity={sc.sensitivity:.2%}, specificity={sc.specificity:.2%}, "
                f"PPV={sc.ppv:.2%}, NPV={sc.npv:.2%}"
            )
            if sc.clinical_action:
                lines.append(f"Clinical recommendation: {sc.clinical_action}")
            lines.append("")

        # ── Section 9: CoP assessment ────────────────────────────
        if result.cop_assessment is not None:
            cop = result.cop_assessment
            lines += [
                "Section 9: Correlate of Protection Assessment",
                "",
                f"CoP classification: {cop.classification}",
            ]
            if cop.criterion_1_met is not None:
                lines.append(f"Criterion 1 (vaccine modifies marker): {'Met' if cop.criterion_1_met else 'Not met'}")
            if cop.criterion_2_met is not None:
                lines.append(f"Criterion 2 (marker predicts outcome): {'Met' if cop.criterion_2_met else 'Not met'}")
            if cop.criterion_3_met is not None:
                lines.append(f"Criterion 3 (explains vaccine effect): {'Met' if cop.criterion_3_met else 'Not met'}")
            if cop.criterion_4_met is not None:
                lines.append(f"Criterion 4 (full surrogate): {'Met' if cop.criterion_4_met else 'Not met'}")
            if cop.ve_explained_proportion is not None:
                lines.append(f"Vaccine efficacy explained: {cop.ve_explained_proportion:.1%}")
            lines.append(f"Summary: {cop.summary}")
            lines.append("")

        # ── Section 9/10: Limitations ────────────────────────────
        section_num = 9
        if result.outcome_analysis is None and result.biomarker_panel is None:
            section_num = 6

        lines += [
            f"Section {section_num}: Limitations, Caveats, and Future Directions",
            "",
            "This analysis is based on unsupervised clustering of quantitative immune parameters. "
            "Cluster assignments are data-driven and require validation with orthogonal methods, "
            "including independent cohorts, clinical endpoints, and functional immune assays.",
            "",
            "DOUBLE-DIPPING CAVEAT: Statistical tests on features used for clustering have inflated "
            "significance levels. Effect sizes should be prioritized over p-values for biological interpretation.",
            "",
            "CIRCULAR VALIDATION CAVEAT: Machine learning AUROC and cross-validation metrics measure "
            "cluster separability within the learned feature space, not independent clinical validity. "
            "External validation on prospective, independent cohorts is essential.",
            "",
            "To advance these findings, we recommend: (1) validation in an independent vaccine study cohort; "
            "(2) prospective assessment of outcome (infection, disease, antibody durability); "
            "(3) functional validation (e.g., neutralising antibodies, T cell assays, epitope mapping); "
            "(4) investigation of mechanistic drivers using transcriptomics or systems serology.",
        ]

        if not self.is_available():
            lines.append("")
            lines.append(
                "NOTE: LLM-based interpretation was unavailable (no API key). "
                "This template provides structured output. For detailed biological interpretation, "
                "configure an OpenAI or DeepSeek API key."
            )

        lines += [
            "",
            "Generated by VaxScope",
        ]

        return "\n".join(lines)
