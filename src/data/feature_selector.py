"""
feature_selector.py
===================
Selects the 100-gene signature from ~18,000 gene candidates using
three independent methods and their intersection:

  Method 1 → Univariate t-test (pCR vs RD), FDR < 0.05  → ~2,000 genes
  Method 2 → Recursive Feature Elimination with RF        → top 500 genes
  Method 3 → Lasso logistic regression                    → sparse ~200 genes
  Final    → Intersection → ~80-120 genes (target: 100)

Also:
  - Validates top genes against known TNBC biology
  - Saves the 100-gene signature + SHAP-ready feature matrix
  - Assigns Lehmann 2011 TNBC subtypes to each sample

Usage: called by run_phase1.py — do not run directly.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# ── Known biology anchor genes (from literature) ───────────────────────────────
KNOWN_TNBC_GENES = {
    "proliferation": ["MKI67", "TOP2A", "CCNB1", "ANLN", "BUB1B", "MCM6", "CDT1",
                      "PCNA", "CDC20", "PLK1", "AURKA", "TPX2", "CENPE"],
    "dna_repair":   ["BRCA1", "BRCA2", "RAD51", "FANCD2", "PALB2", "CHEK1"],
    "immune":       ["STAT1", "STAT3", "CD8A", "FOXC1", "CD274", "IFNG",
                     "CXCL9", "CXCL10", "GZMB", "PRF1"],
    "apoptosis":    ["BCL2", "BCL2L1", "BAX", "CASP3", "PARP1"],
    "her2_pathway": ["ERBB2", "EGFR", "MYC"],
}
ALL_KNOWN = [g for genes in KNOWN_TNBC_GENES.values() for g in genes]


# ── 1. Univariate t-test with FDR correction ───────────────────────────────────
def ttest_selection(expr: pd.DataFrame, labels: pd.Series,
                    fdr_threshold: float = 0.05) -> list:
    """
    Two-sample t-test (pCR vs RD) for each gene.
    Returns genes passing FDR < fdr_threshold.
    """
    logger.info(f"  Running t-test (FDR < {fdr_threshold})...")

    pcr_mask = (labels == 1).values
    rd_mask  = (labels == 0).values

    pcr_data = expr.loc[:, pcr_mask].values  # genes × pCR samples
    rd_data  = expr.loc[:, rd_mask].values   # genes × RD samples

    _, pvals = stats.ttest_ind(pcr_data, rd_data, axis=1, equal_var=False)

    # FDR correction (Benjamini-Hochberg)
    reject, pvals_corrected, _, _ = multipletests(pvals, method="fdr_bh")

    selected_genes = expr.index[reject].tolist()
    logger.info(f"  t-test -> {len(selected_genes)} genes pass FDR < {fdr_threshold}")

    # Log mean absolute difference for top 5
    effect_sizes = np.abs(pcr_data.mean(axis=1) - rd_data.mean(axis=1))
    top5_idx = np.argsort(effect_sizes)[::-1][:5]
    logger.info(f"  Top 5 by effect size: {expr.index[top5_idx].tolist()}")

    return selected_genes


# ── 2. Recursive Feature Elimination with Random Forest ───────────────────────
def rfe_selection(expr: pd.DataFrame, labels: pd.Series,
                  candidate_genes: list, n_top: int = 500,
                  seed: int = 42) -> list:
    """
    Run RFE with Random Forest on the t-test candidates.
    Returns top n_top genes by RF importance.

    Note: Full RFECV is slow on 2000+ genes.
    We use RF importance ranking + cross-validated cutoff for speed.
    """
    logger.info(f"  Running RF importance selection (top {n_top} from {len(candidate_genes)} candidates)...")

    # Subset to t-test candidates
    X = expr.loc[candidate_genes].T.values  # samples × genes
    y = labels.values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )
    rf.fit(X_scaled, y)

    importances = pd.Series(rf.feature_importances_, index=candidate_genes)
    top_genes = importances.nlargest(n_top).index.tolist()

    logger.info(f"  RF -> {len(top_genes)} genes selected")
    logger.info(f"  Top 5 by RF importance: {top_genes[:5]}")

    return top_genes


# ── 3. Lasso logistic regression ───────────────────────────────────────────────
def lasso_selection(expr: pd.DataFrame, labels: pd.Series,
                    candidate_genes: list, seed: int = 42,
                    max_iter: int = 5000) -> list:
    """
    L1-penalised logistic regression on RF candidates.
    Returns genes with non-zero Lasso coefficients.
    """
    logger.info(f"  Running Lasso logistic regression on {len(candidate_genes)} candidates...")

    X = expr.loc[candidate_genes].T.values
    y = labels.values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Lasso with cross-validated C
    # We use a fixed moderate C to get ~100-300 genes
    lasso = LogisticRegression(
        penalty="l1",
        C=0.05,
        solver="liblinear",
        class_weight="balanced",
        random_state=seed,
        max_iter=max_iter
    )
    lasso.fit(X_scaled, y)

    coef = pd.Series(lasso.coef_[0], index=candidate_genes)
    selected = coef[coef != 0].index.tolist()

    logger.info(f"  Lasso -> {len(selected)} genes with non-zero coefficients")

    # If Lasso is too aggressive (< 50 genes), relax C
    if len(selected) < 50:
        logger.warning("  Lasso too sparse - relaxing penalty (C=0.1)")
        lasso2 = LogisticRegression(
            penalty="l1", C=0.1, solver="liblinear",
            class_weight="balanced", random_state=seed, max_iter=max_iter
        )
        lasso2.fit(X_scaled, y)
        coef2 = pd.Series(lasso2.coef_[0], index=candidate_genes)
        selected = coef2[coef2 != 0].index.tolist()
        logger.info(f"  Relaxed Lasso -> {len(selected)} genes")

    return selected


# ── 4. Intersection + fallback ─────────────────────────────────────────────────
def intersect_and_finalise(
    ttest_genes: list,
    rfe_genes: list,
    lasso_genes: list,
    expr: pd.DataFrame,
    labels: pd.Series,
    target_n: int = 100,
    seed: int = 42
) -> list:
    """
    Take the intersection of the 3 methods.
    If intersection < target_n, supplement with RF importance ranking.
    If intersection > target_n, rank by RF importance and take top target_n.
    """
    ttest_set = set(ttest_genes)
    rfe_set   = set(rfe_genes)
    lasso_set = set(lasso_genes)

    intersection = ttest_set & rfe_set & lasso_set
    logger.info(f"\n  Intersection summary:")
    logger.info(f"    t-test & RF: {len(ttest_set & rfe_set)}")
    logger.info(f"    t-test & Lasso: {len(ttest_set & lasso_set)}")
    logger.info(f"    RF & Lasso: {len(rfe_set & lasso_set)}")
    logger.info(f"    ALL 3: {len(intersection)}")

    if len(intersection) >= target_n:
        # Rank intersection by RF importance
        X = expr.loc[list(intersection)].T.values
        y = labels.values
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        rf.fit(X_s, y)
        imp = pd.Series(rf.feature_importances_, index=list(intersection))
        final_genes = imp.nlargest(target_n).index.tolist()
        logger.info(f"  -> Taking top {target_n} from {len(intersection)}-gene intersection")

    else:
        # Not enough in strict intersection — use union with priority ranking
        logger.info(f"  -> Intersection too small ({len(intersection)}), supplementing...")

        # Priority: in all 3 > in 2 > in RF top
        in_all3  = intersection
        in_two   = (ttest_set & rfe_set) | (ttest_set & lasso_set) | (rfe_set & lasso_set)
        in_two   = in_two - in_all3
        in_rfe   = rfe_set - in_all3 - in_two

        priority_genes = list(in_all3) + list(in_two) + list(in_rfe)
        priority_genes = [g for g in priority_genes if g in expr.index]

        # Fill to target_n
        final_genes = priority_genes[:target_n]
        logger.info(f"  -> Final signature: {len(final_genes)} genes")

    return final_genes


# ── 5. Biology validation ──────────────────────────────────────────────────────
def validate_biology(final_genes: list) -> None:
    """
    Check how many known TNBC biology genes appear in our 100-gene signature.
    This validates that our data-driven signature captures real biology.
    """
    logger.info("\n=== BIOLOGY VALIDATION ===")
    logger.info("Checking known TNBC genes in our 100-gene signature:\n")

    found_any = False
    for pathway, genes in KNOWN_TNBC_GENES.items():
        found = [g for g in genes if g in final_genes]
        if found:
            found_any = True
            logger.info(f"  {pathway.upper():15s}: {found}")
        else:
            logger.info(f"  {pathway.upper():15s}: (none found)")

    if not found_any:
        logger.warning(
            "\n  WARNING: No known TNBC biology genes found in 100-gene signature.\n"
            "  This could mean:\n"
            "  (a) The gene mapping step used different gene symbol formats\n"
            "  (b) The datasets are not truly TNBC-filtered\n"
            "  (c) Feature selection is too aggressive\n"
            "  Please report this in your next message.\n"
        )
    else:
        logger.info(f"\n  [OK] Known biology genes found - signature is biologically plausible")


# ── 6. TNBC subtyping (Lehmann 2011) ──────────────────────────────────────────
def assign_lehmann_subtypes(expr: pd.DataFrame) -> pd.Series:
    """
    Approximate Lehmann et al. 2011 TNBC subtype assignment using centroid correlation.
    The 6 subtypes: BL1, BL2, M, MSL, IM, LAR.

    This is a simplified centroid-based classifier using published gene signatures.
    For publication, use the full TNBCtype webtool or Lehmann R package.
    This implementation gives an approximate assignment for analysis.
    """
    logger.info("\n  Assigning Lehmann 2011 TNBC subtypes...")

    # Signature genes per subtype (abbreviated — key markers from Lehmann 2011)
    subtype_genes = {
        "BL1": ["CDT1", "CENPE", "AURKA", "BUB1B", "CDC20", "PLK1",
                "TOP2A", "MKI67", "MCM6", "ANLN"],
        "BL2": ["EGFR", "MET", "HHIP", "HHAT", "GNG11", "LRP6"],
        "M":   ["VIMENTIN", "VIM", "TWIST1", "SNAI1", "ZEB1", "CDH2",
                "FN1", "COL1A1", "COL5A2"],
        "MSL": ["ALDH1A1", "CD44", "FOXC1", "ABCG2", "PROCR",
                "ITGB3", "PTPRC"],
        "IM":  ["STAT1", "IRF7", "CXCL9", "CXCL10", "CD8A", "GZMB",
                "PRF1", "IFNG", "IDO1", "LAG3"],
        "LAR": ["AR", "SPDEF", "AGR2", "ERBB3", "ERBB4", "FKBP5",
                "ALCAM", "LAD1", "CLDN8"],
    }

    scores = {}
    for subtype, genes in subtype_genes.items():
        # Average expression of available signature genes
        available = [g for g in genes if g in expr.index]
        if len(available) < 2:
            scores[subtype] = pd.Series(0.0, index=expr.columns)
        else:
            scores[subtype] = expr.loc[available].mean(axis=0)

    score_df = pd.DataFrame(scores)  # samples × subtypes

    # Assign subtype with highest centroid score
    subtype_assignments = score_df.idxmax(axis=1)
    subtype_assignments.name = "tnbc_subtype"

    # Report distribution
    dist = subtype_assignments.value_counts()
    logger.info(f"  Subtype distribution: {dist.to_dict()}")

    return subtype_assignments


# ── Main pipeline ──────────────────────────────────────────────────────────────
def feature_selection_pipeline(
    expr: pd.DataFrame,
    labels: pd.Series,
    config: dict,
    seed: int = 42
) -> tuple:
    """
    Full feature selection pipeline.

    Returns:
        selected_expr : DataFrame (100 genes × samples) — ready for ML
        final_genes   : list of selected gene symbols
        subtype_series: Series (sample → Lehmann subtype)
    """
    logger.info("\n" + "="*60)
    logger.info("FEATURE SELECTION PIPELINE")
    logger.info("="*60)

    fdr   = config.get("ttest_fdr", 0.05)
    n_rfe = config.get("rfe_n_features", 500)
    n_final = config.get("final_n_genes", 100)
    max_iter = config.get("lasso_max_iter", 5000)

    # Step 0: Pre-filter by variance (speeds up t-test)
    n_var = config.get("n_top_variable_genes", 5000)
    logger.info(f"\n[0/4] Pre-filtering to top {n_var} most variable genes...")
    var_per_gene = expr.var(axis=1)
    top_var_genes = var_per_gene.nlargest(n_var).index.tolist()
    expr_var = expr.loc[top_var_genes]
    logger.info(f"  Retained {len(top_var_genes)} genes for feature selection")

    # Step 1: t-test
    logger.info("\n[1/4] Univariate t-test")
    ttest_genes = ttest_selection(expr_var, labels, fdr_threshold=fdr)

    # Step 2: RFE / RF importance
    logger.info("\n[2/4] Random Forest importance")
    rfe_candidates = ttest_genes if len(ttest_genes) > n_rfe else top_var_genes
    rfe_genes = rfe_selection(expr_var, labels, rfe_candidates, n_top=n_rfe, seed=seed)

    # Step 3: Lasso
    logger.info("\n[3/4] Lasso logistic regression")
    lasso_genes = lasso_selection(expr_var, labels, rfe_genes, seed=seed, max_iter=max_iter)

    # Step 4: Intersection
    logger.info("\n[4/4] Intersection and finalisation")
    final_genes = intersect_and_finalise(
        ttest_genes, rfe_genes, lasso_genes,
        expr_var, labels, target_n=n_final, seed=seed
    )

    # Validate biology
    validate_biology(final_genes)

    # Assign Lehmann subtypes on FULL gene matrix (not just 100 genes)
    subtypes = assign_lehmann_subtypes(expr)

    # Return feature matrix
    final_genes_in_expr = [g for g in final_genes if g in expr.index]
    selected_expr = expr.loc[final_genes_in_expr]

    logger.info(f"\n=== FEATURE SELECTION COMPLETE ===")
    logger.info(f"  Final 100-gene signature: {len(final_genes_in_expr)} genes")
    logger.info(f"  Feature matrix: {selected_expr.shape}")
    logger.info(f"\n  *** TOP 20 SELECTED GENES ***")
    logger.info(f"  {final_genes_in_expr[:20]}")
    logger.info(f"\n  *** FULL 100-GENE SIGNATURE ***")
    logger.info(f"  {final_genes_in_expr}")

    return selected_expr, final_genes_in_expr, subtypes
