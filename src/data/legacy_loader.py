"""
legacy_loader.py
================
Loads pre-extracted GEO expression + clinical data from legacy CSV files
(old project format) instead of re-downloading. Applies strict TNBC filter
(ER-/PR-/HER2-) and returns format compatible with run_phase1 pipeline.

Expected legacy layout:
  legacy_dir/GSE20271/GSE20271_expression.csv  (probes × samples)
  legacy_dir/GSE20271/GSE20271_clinical.csv
  legacy_dir/GSE20194/GSE20194_expression.csv
  legacy_dir/GSE20194/GSE20194_clinical.csv

Probe-gene mapping: from config/gpl96_probe_gene.csv (run scripts/fetch_gpl96_mapping.py)
"""

import os
import re
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

REC_NEG = {"negative", "neg", "-", "n", "0", "false", "no"}
REC_POS = {"positive", "pos", "+", "p", "1", "true", "yes", "1+", "2+", "3+"}
PCR_POS = {"pcr", "1", "yes", "true", "complete response", "cr"}
PCR_NEG = {"rd", "0", "no", "false", "residual disease", "residual", "nr"}


def _parse_receptor(val):
    """True=negative (TNBC), False=positive (non-TNBC), None=unknown."""
    v = str(val).lower().strip()
    if v in REC_NEG or v == "n":
        return True
    if v in REC_POS or v == "p" or "pos" in v:
        return False
    return None


def _parse_pcr(val):
    """1=pCR, 0=RD, NaN=unknown."""
    v = str(val).lower().strip()
    if v in PCR_POS or v.startswith("pcr"):
        return 1
    if v in PCR_NEG or "resid" in v:
        return 0
    return np.nan


def _load_clinical_gse20271(path: str) -> pd.DataFrame:
    """GSE20271: columns include 'pcr or rd', 'er status', 'pr status', 'her 2 status'."""
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()

    out = pd.DataFrame(index=df.index)
    out["pcr"] = df["pcr or rd"].apply(_parse_pcr) if "pcr or rd" in df.columns else np.nan

    for col_alt, out_key in [
        (["er status", "er_status", "er"], "er_neg"),
        (["pr status", "pr_status", "pr"], "pr_neg"),
        (["her 2 status", "her2 status", "her2_status", "her2"], "her2_neg"),
    ]:
        col = next((c for c in col_alt if c in df.columns), None)
        if col:
            out[out_key] = df[col].apply(_parse_receptor)
        else:
            out[out_key] = None
    return out


def _load_clinical_gse20194(path: str) -> pd.DataFrame:
    """GSE20194: er_status, pr_status use P/N; her2 status; pcr_vs_rd."""
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()

    out = pd.DataFrame(index=df.index)
    out["pcr"] = df["pcr_vs_rd"].apply(_parse_pcr) if "pcr_vs_rd" in df.columns else np.nan

    for col_alt, out_key in [
        (["er_status", "er status", "er"], "er_neg"),
        (["pr_status", "pr status", "pr"], "pr_neg"),
        (["her2 status", "her2_status", "her 2 status"], "her2_neg"),
    ]:
        col = next((c for c in col_alt if c in df.columns), None)
        if col:
            out[out_key] = df[col].apply(_parse_receptor)
        else:
            out[out_key] = None
    return out


def _load_probe_gene_map(config_dir: str) -> dict:
    """Load probe->gene from config/gpl96_probe_gene.csv."""
    path = os.path.join(config_dir, "gpl96_probe_gene.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"GPL96 mapping not found at {path}. "
            "Run: python scripts/fetch_gpl96_mapping.py"
        )
    df = pd.read_csv(path)
    return dict(zip(df["probe_id"].astype(str), df["gene"].astype(str)))


def load_legacy_geodata(
    geo_ids: list,
    legacy_dir: str,
    config_dir: str = "config",
) -> tuple:
    """
    Load expression + clinical from legacy CSVs, filter to TNBC, return
    format expected by run_phase1.

    Returns:
        combined_expr  : DataFrame (probes × samples)
        labels         : Series (sample_id -> 0/1)
        batch          : Series (sample_id -> dataset)
        probe_gene_maps: dict {gse_id: {probe_id: gene}}
    """
    logger.info("=" * 60)
    logger.info("LOADING LEGACY DATA (no GEO download)")
    logger.info("=" * 60)

    probe_gene = _load_probe_gene_map(config_dir)
    probe_gene_maps = {gid: probe_gene for gid in geo_ids}

    clinical_loaders = {
        "GSE20271": _load_clinical_gse20271,
        "GSE20194": _load_clinical_gse20194,
    }

    all_expr = {}
    all_labels = {}
    all_batch = {}

    for gse_id in geo_ids:
        expr_path = os.path.join(legacy_dir, gse_id, f"{gse_id}_expression.csv")
        clin_path = os.path.join(legacy_dir, gse_id, f"{gse_id}_clinical.csv")

        if not os.path.exists(expr_path) or not os.path.exists(clin_path):
            logger.warning(f"  {gse_id}: missing files, skipping")
            continue

        logger.info(f"\n  Loading {gse_id}...")
        expr = pd.read_csv(expr_path, index_col=0)
        expr.index = expr.index.astype(str).str.strip()
        expr.columns = expr.columns.astype(str).str.strip()

        loader = clinical_loaders.get(gse_id, _load_clinical_gse20194)
        clin = loader(clin_path)

        common = expr.columns.intersection(clin.index)
        expr = expr[common]
        clin = clin.loc[common]

        # Strict TNBC: ER-/PR-/HER2-
        has_er = clin["er_neg"].notna().sum() > len(clin) * 0.3
        has_pr = clin["pr_neg"].notna().sum() > len(clin) * 0.3
        has_her2 = clin["her2_neg"].notna().sum() > len(clin) * 0.3

        if has_er and has_pr and has_her2:
            mask = (
                (clin["er_neg"] == True)
                & (clin["pr_neg"] == True)
                & (clin["her2_neg"] == True)
            )
            clin = clin[mask]
            expr = expr[clin.index]
            logger.info(f"    Strict TNBC filter -> {len(expr.columns)} samples")
        else:
            logger.warning(f"    Partial receptor coverage, keeping all {len(expr.columns)} samples")

        # Drop samples without pCR label
        labelled = clin.dropna(subset=["pcr"])
        if len(labelled) < 10:
            logger.warning(f"    {gse_id}: Only {len(labelled)} with pCR label, skipping")
            continue

        expr = expr[labelled.index]
        labels_gse = labelled["pcr"].astype(int)
        batch_gse = pd.Series(gse_id, index=labelled.index)

        all_expr[gse_id] = expr
        all_labels.update(labels_gse.to_dict())
        all_batch.update(batch_gse.to_dict())

        logger.info(f"    pCR={int((labels_gse==1).sum())} RD={int((labels_gse==0).sum())}")

    if not all_expr:
        raise RuntimeError("No legacy data loaded. Check paths and TNBC filter.")

    # Align probes (intersection)
    probe_sets = [set(df.index) for df in all_expr.values()]
    common_probes = set.intersection(*probe_sets)
    logger.info(f"\n  Common probes: {len(common_probes)}")

    parts = [df.loc[list(common_probes)] for df in all_expr.values()]
    combined_expr = pd.concat(parts, axis=1)
    combined_expr = combined_expr.loc[:, ~combined_expr.columns.duplicated()]

    labels_series = pd.Series(all_labels, name="pcr", dtype=int)
    batch_series = pd.Series(all_batch, name="batch")

    common_samples = combined_expr.columns.intersection(labels_series.index)
    combined_expr = combined_expr[common_samples]
    labels_series = labels_series[common_samples]
    batch_series = batch_series[common_samples]

    logger.info("\n=== LEGACY LOAD COMPLETE ===")
    logger.info(f"  Matrix: {combined_expr.shape[0]} probes x {combined_expr.shape[1]} samples")
    logger.info(f"  pCR=1: {(labels_series==1).sum()} RD=0: {(labels_series==0).sum()}")
    logger.info(f"  pCR rate: {(labels_series==1).mean()*100:.1f}%")
    for ds in batch_series.unique():
        n = (batch_series == ds).sum()
        ds_labels = labels_series[batch_series == ds]
        logger.info(f"  {ds}: {n} samples (pCR={int((ds_labels==1).sum())} RD={int((ds_labels==0).sum())})")

    return combined_expr, labels_series, batch_series, probe_gene_maps
