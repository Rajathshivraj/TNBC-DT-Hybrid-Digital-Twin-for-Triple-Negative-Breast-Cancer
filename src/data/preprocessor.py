"""
preprocessor.py
===============
Takes raw combined expression matrix (probes × samples) and:
  1. Applies log2 transformation if data is not already log-scale
  2. Quantile normalises within each dataset
  3. Maps probes to gene symbols (keeps probe with highest IQR per gene)
  4. Runs ComBat batch correction across datasets
  5. Saves processed matrix to parquet

Usage: called by run_phase1.py — do not run directly.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from pycombat import Combat
logger = logging.getLogger(__name__)


# ── 1. Log2 transformation ─────────────────────────────────────────────────────
def log2_transform_if_needed(expr: pd.DataFrame, threshold: float = 100.0) -> pd.DataFrame:
    """
    If max expression > threshold, data is likely on linear scale → apply log2(x+1).
    Affymetrix RMA-processed data is typically already log2; raw MAS5 is linear.
    """
    max_val = expr.values.max()
    logger.info(f"  Max expression value: {max_val:.2f}")

    if max_val > threshold:
        logger.info(f"  -> Applying log2(x+1) transform (max > {threshold})")
        expr = np.log2(expr.clip(lower=0) + 1)
    else:
        logger.info(f"  -> Data appears already log-scale, skipping transform")

    return expr


# ── 2. Quantile normalisation ──────────────────────────────────────────────────
def quantile_normalise(expr: pd.DataFrame) -> pd.DataFrame:
    """
    Quantile normalise a probes × samples DataFrame.
    Each sample's distribution is forced to match the mean distribution across samples.
    Standard preprocessing for Affymetrix microarray data.
    """
    logger.info(f"  Quantile normalising {expr.shape[1]} samples...")
    arr = expr.values.astype(float)

    # Rank each column
    rank_mean = np.sort(arr, axis=0).mean(axis=1)

    normalised = np.empty_like(arr)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        order  = np.argsort(col)
        ranks  = np.argsort(order)
        normalised[:, j] = rank_mean[ranks]

    result = pd.DataFrame(normalised, index=expr.index, columns=expr.columns)
    logger.info("  Quantile normalisation complete")
    return result


def quantile_normalise_per_batch(expr: pd.DataFrame, batch: pd.Series) -> pd.DataFrame:
    """
    Apply quantile normalisation separately within each dataset/batch,
    then concatenate. This is correct — we normalise within each study
    before cross-study ComBat correction.
    """
    parts = []
    for dataset_name in batch.unique():
        samples = batch[batch == dataset_name].index.tolist()
        samples = [s for s in samples if s in expr.columns]
        if not samples:
            continue
        logger.info(f"  Normalising batch '{dataset_name}' ({len(samples)} samples)")
        normed = quantile_normalise(expr[samples])
        parts.append(normed)

    combined = pd.concat(parts, axis=1)
    # Restore original column order
    combined = combined[expr.columns]
    return combined


# ── 3. Probe → Gene mapping ────────────────────────────────────────────────────
def map_probes_to_genes(expr: pd.DataFrame, probe_gene_maps: dict,
                        batch: pd.Series) -> pd.DataFrame:
    """
    Map probe IDs to gene symbols using platform annotation.
    For genes with multiple probes, keep the probe with highest IQR (most variable).

    probe_gene_maps: dict of {gse_id: {probe_id: gene_symbol}}
    batch: Series mapping sample_id → dataset
    """
    logger.info("  Mapping probes to gene symbols...")

    # Build a unified probe→gene map across all platforms
    unified_map = {}
    for gse_id, pmap in probe_gene_maps.items():
        for probe_id, gene in pmap.items():
            if probe_id not in unified_map:
                unified_map[probe_id] = gene
            # If conflict: keep the mapping if gene is the same, else flag
            elif unified_map[probe_id] != gene:
                # Platforms may differ; don't overwrite — keep first
                pass

    # Map probes that are in our expression matrix
    probe_ids_in_expr = expr.index.tolist()
    mapped_probes = {p: unified_map[p] for p in probe_ids_in_expr if p in unified_map}

    logger.info(f"  Probes in matrix: {len(probe_ids_in_expr)}")
    logger.info(f"  Probes with gene mapping: {len(mapped_probes)}")

    if len(mapped_probes) < 100:
        logger.warning(
            "\n  WARNING: Very few probe->gene mappings found. "
            "This may indicate the platform annotation columns have unusual names. "
            "Check geo_downloader.py -> get_probe_to_gene_map() and look at the "
            "column names printed during download.\n"
        )

    # Filter expression to mapped probes only
    mapped_expr = expr.loc[list(mapped_probes.keys())].copy()
    mapped_expr.index = [mapped_probes[p] for p in mapped_expr.index]
    mapped_expr.index.name = "gene"

    # For duplicate gene symbols (multiple probes), keep highest-IQR probe
    logger.info("  Deduplicating genes (keeping highest-IQR probe per gene)...")
    iqr_per_row = mapped_expr.apply(lambda row: stats.iqr(row.dropna()), axis=1)
    mapped_expr["_iqr"] = iqr_per_row
    mapped_expr = mapped_expr.sort_values("_iqr", ascending=False)
    mapped_expr = mapped_expr[~mapped_expr.index.duplicated(keep="first")]
    mapped_expr = mapped_expr.drop(columns=["_iqr"])

    logger.info(f"  Final gene matrix: {mapped_expr.shape[0]} genes × {mapped_expr.shape[1]} samples")
    return mapped_expr


# ── 4. ComBat batch correction ─────────────────────────────────────────────────
def apply_combat(expr: pd.DataFrame, batch: pd.Series) -> pd.DataFrame:
    """
    Apply ComBat batch correction using pycombat (CoAxLab).
    Corrects for systematic differences between GEO datasets.

    expr  : genes × samples DataFrame (log-scale, quantile-normalised)
    batch : Series mapping sample_id -> batch_label (dataset name)
    """
    logger.info("\n  Applying ComBat batch correction...")
    logger.info(f"  Batch distribution: {batch.value_counts().to_dict()}")

    n_batches = batch.nunique()
    if n_batches < 2:
        logger.info("  Only 1 batch present - skipping ComBat (requires >= 2 batches)")
        return expr.copy()

    # pycombat (CoAxLab) expects Y: [samples x genes], b: batch labels per sample
    aligned_batch = batch[expr.columns].tolist()
    Y = expr.T.values.astype(float)  # samples x genes

    corrected_arr = Combat().fit_transform(Y=Y, b=aligned_batch)
    corrected = pd.DataFrame(
        corrected_arr.T,
        index=expr.index,
        columns=expr.columns
    )

    logger.info("  ComBat batch correction complete")
    logger.info(f"  Corrected matrix shape: {corrected.shape}")

    return corrected


# ── 5. Quality check ───────────────────────────────────────────────────────────
def quality_check(expr: pd.DataFrame, stage: str = "") -> None:
    """Log basic QC metrics."""
    logger.info(f"\n  QC ({stage}):")
    logger.info(f"    Shape  : {expr.shape}")
    logger.info(f"    NaN    : {expr.isna().sum().sum()}")
    logger.info(f"    Min    : {expr.values.min():.3f}")
    logger.info(f"    Max    : {expr.values.max():.3f}")
    logger.info(f"    Mean   : {expr.values.mean():.3f}")
    logger.info(f"    Std    : {expr.values.std():.3f}")


# ── Main pipeline ──────────────────────────────────────────────────────────────
def preprocess_pipeline(
    raw_expr: pd.DataFrame,
    labels: pd.Series,
    batch: pd.Series,
    probe_gene_maps: dict,
    log2_threshold: float = 100.0,
) -> tuple:
    """
    Full preprocessing pipeline.

    Returns:
        combat_expr : DataFrame (genes × samples), batch-corrected
        labels      : Series (aligned to combat_expr columns)
        batch       : Series (aligned)
    """
    logger.info("\n" + "="*60)
    logger.info("PREPROCESSING PIPELINE")
    logger.info("="*60)

    # 1. Log2 transform
    logger.info("\n[1/4] Log2 transformation")
    expr = log2_transform_if_needed(raw_expr, threshold=log2_threshold)
    quality_check(expr, "after log2")

    # 2. Quantile normalise per batch
    logger.info("\n[2/4] Quantile normalisation (per dataset)")
    expr = quantile_normalise_per_batch(expr, batch)
    quality_check(expr, "after quantile norm")

    # 3. Probe → gene mapping
    logger.info("\n[3/4] Probe -> gene mapping")
    expr = map_probes_to_genes(expr, probe_gene_maps, batch)
    quality_check(expr, "after gene mapping")

    # 4. ComBat
    logger.info("\n[4/4] ComBat batch correction")
    expr_corrected = apply_combat(expr, batch)
    quality_check(expr_corrected, "after ComBat")

    # Align labels/batch to final sample set
    common = expr_corrected.columns.intersection(labels.index)
    expr_corrected = expr_corrected[common]
    labels_out = labels[common]
    batch_out  = batch[common]

    logger.info("\n=== PREPROCESSING COMPLETE ===")
    logger.info(f"  Final matrix: {expr_corrected.shape[0]} genes × {expr_corrected.shape[1]} samples")
    logger.info(f"  Labels: pCR=1: {(labels_out==1).sum()}, RD=0: {(labels_out==0).sum()}")

    return expr_corrected, labels_out, batch_out
