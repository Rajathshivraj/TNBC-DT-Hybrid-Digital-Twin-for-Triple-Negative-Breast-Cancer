"""
run_phase1.py
=============
Phase 1 runner: Data Foundation
  1. Downloads 4 GEO datasets (GSE25055, GSE25065, GSE20194, GSE20271)
  2. Filters to TNBC patients (ER-/PR-/HER2-)
  3. Preprocesses: log2 → quantile norm → gene mapping → ComBat
  4. Feature selection: t-test ∩ RF ∩ Lasso → 100-gene signature
  5. Assigns Lehmann 2011 TNBC subtypes
  6. Saves all outputs to data/processed/

Run from the TNBC-DT project root (activate venv or conda first — see docs/STARTUP_GUIDE.md):
  python run_phase1.py

Expected time: 20-60 minutes (mostly download time for GEO data)
All outputs will be saved to data/processed/
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import yaml

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("outputs/phase1_run.log", mode="w"),
    ]
)
logger = logging.getLogger("run_phase1")

# ── Add src to path ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data.geo_downloader import download_all
from data.preprocessor import preprocess_pipeline
from data.feature_selector import feature_selection_pipeline


def main():
    logger.info("="*70)
    logger.info("TNBC-DT Phase 1: Data Foundation")
    logger.info("="*70)

    # ── Load config ────────────────────────────────────────────────────────
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    geo_ids   = cfg["datasets"]["geo_ids"]
    raw_dir   = cfg["datasets"]["raw_dir"]
    proc_dir  = cfg["datasets"]["processed_dir"]
    use_legacy = cfg["datasets"].get("use_legacy", False)
    legacy_dir = cfg["datasets"].get("legacy_dir", "data/legacy")
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    logger.info(f"\nDatasets: {geo_ids}")
    logger.info(f"Processed directory : {proc_dir}")
    if use_legacy:
        logger.info(f"Using LEGACY data from: {legacy_dir} (no download)")
    else:
        logger.info(f"Raw data directory  : {raw_dir}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 1: Load GEO data (legacy CSV or download)
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "="*70)
    logger.info("STEP 1: Loading GEO data")
    logger.info("="*70)

    if use_legacy:
        from data.legacy_loader import load_legacy_geodata
        combined_expr, labels, batch, probe_gene_maps = load_legacy_geodata(
            geo_ids, legacy_dir, config_dir="config"
        )
    else:
        logger.info("This will take 10-40 minutes depending on your connection speed.")
        logger.info("Files are cached after first download.\n")
        combined_expr, labels, batch, probe_gene_maps = download_all(geo_ids, raw_dir)

    # Save raw combined
    raw_path = os.path.join(proc_dir, "raw_combined.parquet")
    combined_expr.to_parquet(raw_path)
    labels.to_csv(os.path.join(proc_dir, "labels.csv"))
    batch.to_csv(os.path.join(proc_dir, "batch_labels.csv"))
    logger.info(f"\nRaw combined matrix saved -> {raw_path}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2: Preprocessing
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "="*70)
    logger.info("STEP 2: Preprocessing (log2 -> quantile norm -> gene map -> ComBat)")
    logger.info("="*70)

    combat_expr, labels_aligned, batch_aligned = preprocess_pipeline(
        raw_expr=combined_expr,
        labels=labels,
        batch=batch,
        probe_gene_maps=probe_gene_maps,
        log2_threshold=cfg["preprocessing"]["log2_threshold"],
    )

    # Save ComBat-corrected matrix
    combat_path = os.path.join(proc_dir, "combat_corrected.parquet")
    combat_expr.to_parquet(combat_path)
    labels_aligned.to_csv(os.path.join(proc_dir, "labels_aligned.csv"))
    batch_aligned.to_csv(os.path.join(proc_dir, "batch_aligned.csv"))
    logger.info(f"\nComBat-corrected matrix saved -> {combat_path}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 3: Feature selection
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "="*70)
    logger.info("STEP 3: Feature selection (t-test & RF & Lasso -> 100 genes)")
    logger.info("="*70)

    selected_expr, final_genes, subtypes = feature_selection_pipeline(
        expr=combat_expr,
        labels=labels_aligned,
        config=cfg["feature_selection"],
        seed=SEED
    )

    # Save feature-selected matrix
    feat_path = os.path.join(proc_dir, "feature_selected_100gene.parquet")
    selected_expr.to_parquet(feat_path)

    # Save gene list
    gene_df = pd.DataFrame({"gene": final_genes, "rank": range(1, len(final_genes)+1)})
    gene_df.to_csv(os.path.join(proc_dir, "100_gene_signature.csv"), index=False)

    # Save subtypes
    subtypes.to_csv(os.path.join(proc_dir, "lehmann_subtypes.csv"))

    logger.info(f"\nFeature matrix saved      -> {feat_path}")
    logger.info(f"100-gene list saved       -> {proc_dir}/100_gene_signature.csv")
    logger.info(f"Lehmann subtypes saved    -> {proc_dir}/lehmann_subtypes.csv")

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 1 SUMMARY — copy this into your next message to Claude
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "="*70)
    logger.info("PHASE 1 COMPLETE - PASTE THE FOLLOWING INTO YOUR NEXT MESSAGE:")
    logger.info("="*70)

    logger.info(f"\n  Total TNBC samples: {selected_expr.shape[1]}")
    logger.info(f"  pCR=1 (responders): {(labels_aligned==1).sum()}")
    logger.info(f"  RD=0 (non-responders): {(labels_aligned==0).sum()}")
    logger.info(f"  pCR rate: {(labels_aligned==1).mean()*100:.1f}%")
    logger.info(f"\n  Datasets contributing samples:")
    for ds, n in batch_aligned.value_counts().items():
        logger.info(f"    {ds}: {n} samples")
    logger.info(f"\n  Genes in signature: {len(final_genes)}")
    logger.info(f"\n  TOP 20 GENES (paste these!):")
    logger.info(f"  {final_genes[:20]}")
    logger.info(f"\n  Lehmann subtype distribution:")
    logger.info(f"  {subtypes.value_counts().to_dict()}")
    logger.info(f"\n  Files saved:")
    for fname in ["raw_combined.parquet", "combat_corrected.parquet",
                  "feature_selected_100gene.parquet", "100_gene_signature.csv",
                  "labels_aligned.csv", "lehmann_subtypes.csv"]:
        fpath = os.path.join(proc_dir, fname)
        if os.path.exists(fpath):
            size = os.path.getsize(fpath) / (1024*1024)
            logger.info(f"    [OK] {fname} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
