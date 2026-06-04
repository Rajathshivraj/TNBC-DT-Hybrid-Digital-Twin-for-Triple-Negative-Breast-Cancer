"""
geo_downloader.py  (v2 — with supplementary clinical fetching)
==============================================================
Downloads 4 GEO datasets, fetches clinical annotations from supplementary
files when sample metadata is insufficient (GSE25055, GSE25065, GSE20194),
and filters to TNBC patients (ER-/PR-/HER2-).

Architecture
------------
For each dataset we do:
  1. Download expression matrix via GEOparse (cached locally)
  2. Try to get clinical data from sample metadata (characteristics_ch1)
  3. If insufficient (<30% coverage for pCR):
       -> download supplementary files via clinical_fetcher
  4. Merge expression + clinical on sample ID
  5. Filter to TNBC + labelled patients

Called by run_phase1.py — do not run directly.
"""

import os
import re
import logging
import numpy as np
import pandas as pd
import GEOparse

from data.clinical_fetcher import fetch_clinical_annotations

logger = logging.getLogger(__name__)

GEO_IDS = ["GSE25055", "GSE25065", "GSE20194", "GSE20271"]

# ---- Expression extraction ---------------------------------------------------

def extract_expression(gse) -> pd.DataFrame:
    expr_dict = {}
    for gsm_name, gsm in gse.gsms.items():
        if gsm.table is None or len(gsm.table) == 0:
            continue
        tbl = gsm.table[["ID_REF", "VALUE"]].copy()
        tbl["VALUE"] = pd.to_numeric(tbl["VALUE"], errors="coerce")
        tbl = tbl.dropna().drop_duplicates("ID_REF")
        expr_dict[gsm_name] = tbl.set_index("ID_REF")["VALUE"]
    expr_df = pd.DataFrame(expr_dict)
    logger.info(f"  Expression: {expr_df.shape[0]} probes x {expr_df.shape[1]} samples")
    return expr_df

# ---- Metadata clinical extraction --------------------------------------------

def _parse_characteristics(gsm) -> dict:
    chars = {}
    for key, val in gsm.metadata.items():
        if "characteristic" not in key.lower():
            continue
        v = val[0] if isinstance(val, list) and val else val
        if not isinstance(v, str):
            continue
        if ": " in v:
            k, vs = v.split(": ", 1)
            chars[k.strip().lower()] = vs.strip().lower()
        else:
            chars[f"_raw_{key}"] = v.strip().lower()
    return chars

PCR_POS   = {"pcr","1","yes","true","complete response","cr","path cr",
             "pcr (path cr)","pathologic complete response"}
PCR_NEG   = {"rd","0","no","false","residual disease","residual","nr",
             "not pcr","no pcr","non-pcr"}
REC_NEG   = {"negative","neg","-","0","false","no"}
REC_POS   = {"positive","pos","+","1","true","yes","1+","2+","3+"}
PCR_KEYS  = {"pcr","pcr or rd","response","pathologic response","path response",
             "chemotherapy response","treatment response","path cr","pcr status"}
ER_KEYS   = {"er","er status","estrogen receptor","er receptor",
             "estrogen receptor status"}
PR_KEYS   = {"pr","pr status","progesterone receptor",
             "progesterone receptor status","pgr"}
HER2_KEYS = {"her2","her2 status","erbb2","her-2","her2 final status"}

def _parse_receptor(val):
    v = val.lower().strip()
    if v in REC_NEG or "neg" in v:
        return True
    if v in REC_POS or "pos" in v or "ampl" in v:
        return False
    return None

def _parse_pcr(val):
    v = val.lower().strip()
    if v in PCR_POS or v.startswith("pcr"):
        return 1
    if v in PCR_NEG or "resid" in v:
        return 0
    return None

def extract_metadata_clinical(gse) -> pd.DataFrame:
    records = []
    for gsm_name, gsm in gse.gsms.items():
        chars  = _parse_characteristics(gsm)
        r = {"gsm_id": gsm_name, "er_neg": None, "pr_neg": None,
             "her2_neg": None, "pcr": None}
        for ckey, cval in chars.items():
            if ckey in PCR_KEYS  and r["pcr"]     is None: r["pcr"]     = _parse_pcr(cval)
            if ckey in ER_KEYS   and r["er_neg"]  is None: r["er_neg"]  = _parse_receptor(cval)
            if ckey in PR_KEYS   and r["pr_neg"]  is None: r["pr_neg"]  = _parse_receptor(cval)
            if ckey in HER2_KEYS and r["her2_neg"] is None: r["her2_neg"] = _parse_receptor(cval)
        records.append(r)
    return pd.DataFrame(records).set_index("gsm_id")

def metadata_coverage(df) -> dict:
    n = len(df)
    return {col: round(df[col].notna().sum()/n*100, 1) for col in df.columns}

# ---- Probe->gene mapping -----------------------------------------------------

def get_probe_gene_map(gse) -> dict:
    probe_gene = {}
    for gpl_name, gpl in gse.gpls.items():
        if gpl.table is None or len(gpl.table) == 0:
            continue
        tbl = gpl.table
        gene_col = None
        for candidate in ["Gene Symbol","GENE_SYMBOL","gene_assignment",
                          "Gene symbol","Symbol","SYMBOL","GeneSymbol"]:
            if candidate in tbl.columns:
                gene_col = candidate
                break
        if gene_col is None:
            logger.warning(f"  {gpl_name}: no gene symbol col. Cols: {list(tbl.columns)[:8]}")
            continue
        id_col = "ID" if "ID" in tbl.columns else tbl.columns[0]
        for _, row in tbl[[id_col, gene_col]].iterrows():
            probe_id = str(row[id_col]).strip()
            gene_raw = str(row[gene_col]).strip()
            if not gene_raw or gene_raw in {"nan","---","","N/A"}:
                continue
            gene = re.split(r"///|;|,", gene_raw)[0].strip()
            if gene:
                probe_gene[probe_id] = gene
        logger.info(f"  {gpl_name}: {len(probe_gene)} probe->gene mappings")
    return probe_gene

# ---- TNBC filtering ----------------------------------------------------------

def filter_to_tnbc_with_labels(expr_df, clinical_df, gse_id) -> tuple:
    cov = metadata_coverage(clinical_df)
    logger.info(f"  {gse_id} clinical coverage: {cov}")

    has_er   = cov.get("er_neg",   0) > 30
    has_pr   = cov.get("pr_neg",   0) > 30
    has_her2 = cov.get("her2_neg", 0) > 30
    has_pcr  = cov.get("pcr",      0) > 30

    if not has_pcr:
        logger.error(f"  {gse_id}: pCR coverage {cov.get('pcr',0)}% -- cannot use dataset")
        return None, None

    common = expr_df.columns.intersection(clinical_df.index)
    expr   = expr_df[common]
    clin   = clinical_df.loc[common]

    if has_er and has_pr and has_her2:
        mask = ((clin["er_neg"]==True) & (clin["pr_neg"]==True) & (clin["her2_neg"]==True))
        tnbc = clin[mask]
        logger.info(f"  {gse_id}: strict TNBC -> {mask.sum()} / {len(clin)} samples")
    elif has_er:
        mask = (clin["er_neg"] == True)
        tnbc = clin[mask]
        logger.warning(f"  {gse_id}: ER-only filter -> {mask.sum()} samples (HER2 unknown)")
    else:
        tnbc = clin
        logger.warning(f"  {gse_id}: No receptor status -- including all {len(clin)} samples")

    tnbc_labelled = tnbc.dropna(subset=["pcr"])
    logger.info(f"  {gse_id}: {len(tnbc_labelled)} with pCR label | "
               f"pCR={int((tnbc_labelled['pcr']==1).sum())} "
               f"RD={int((tnbc_labelled['pcr']==0).sum())}")

    if len(tnbc_labelled) < 10:
        logger.error(f"  {gse_id}: Only {len(tnbc_labelled)} samples -- skipping")
        return None, None

    return expr[tnbc_labelled.index], tnbc_labelled["pcr"].astype(int)

# ---- Dataset processor -------------------------------------------------------

def process_one_dataset(gse_id, raw_dir) -> dict:
    dest = os.path.join(raw_dir, gse_id)
    os.makedirs(dest, exist_ok=True)
    logger.info(f"\n{'='*60}\nProcessing {gse_id}\n{'='*60}")

    gse = GEOparse.get_GEO(geo=gse_id, destdir=dest, silent=True)
    logger.info(f"  Total samples in GEO: {len(gse.gsms)}")

    expr_df    = extract_expression(gse)
    probe_gene = get_probe_gene_map(gse)

    logger.info("  Checking sample metadata for clinical variables...")
    meta_clinical = extract_metadata_clinical(gse)
    meta_cov = metadata_coverage(meta_clinical)
    logger.info(f"  Metadata coverage: {meta_cov}")

    clinical_df = meta_clinical.copy()

    if meta_cov.get("pcr", 0) < 30:
        logger.info(f"  pCR coverage {meta_cov.get('pcr',0)}% -- fetching supplementary file...")
        suppl = fetch_clinical_annotations(gse_id, raw_dir)

        if suppl is not None:
            logger.info(f"  Supplementary clinical: {suppl.shape}, cols={list(suppl.columns)}")

            # Build sample_id -> gsm_id map from GEO metadata
            num_to_gsm = {}
            for gsm_name, gsm in gse.gsms.items():
                chars = _parse_characteristics(gsm)
                sid = chars.get("sample id", chars.get("sample_id", None))
                if sid:
                    num_to_gsm[str(sid).strip()] = gsm_name
                title = gsm.metadata.get("title", [""])[0]
                if title:
                    num_to_gsm[str(title).strip()] = gsm_name
                # Also map GSM ID to itself (for suppl files that use GSM as row ID)
                num_to_gsm[gsm_name] = gsm_name
                # Map CEL filename stems: GSM505327_fl.CEL -> GSM505327
                for k in list(gsm.metadata.keys()):
                    if "supplementary" in k.lower() or "cel" in k.lower() or "raw" in k.lower():
                        v = gsm.metadata[k]
                        if isinstance(v, list):
                            v = v[0] if v else ""
                        if isinstance(v, str) and "GSM" in v:
                            gsm_from_file = re.search(r"(GSM\d+)", v, re.I)
                            if gsm_from_file:
                                num_to_gsm[gsm_from_file.group(1)] = gsm_name

            logger.info(f"  sample_id->GSM map: {len(num_to_gsm)} entries, "
                       f"examples: {list(num_to_gsm.items())[:3]}")

            # Remap supplementary index to GSM IDs
            remapped = []
            unmatched = []
            for sid, row in suppl.iterrows():
                gsm_id = num_to_gsm.get(str(sid).strip(), None)
                if gsm_id:
                    remapped.append({"gsm_id": gsm_id, **row.to_dict()})
                else:
                    unmatched.append(str(sid))

            logger.info(f"  Remapped {len(remapped)} rows, unmatched {len(unmatched)}")
            if unmatched[:5]:
                logger.info(f"  Unmatched sample IDs (first 5): {unmatched[:5]}")

            if remapped:
                suppl_gsm = pd.DataFrame(remapped).set_index("gsm_id")
                for col in ["er_neg","pr_neg","her2_neg","pcr"]:
                    if col in suppl_gsm.columns:
                        if col not in clinical_df.columns:
                            clinical_df[col] = np.nan
                        common_idx = clinical_df.index.intersection(suppl_gsm.index)
                        for gsm_id in common_idx:
                            if pd.isna(clinical_df.loc[gsm_id, col]):
                                clinical_df.loc[gsm_id, col] = suppl_gsm.loc[gsm_id, col]
                new_cov = metadata_coverage(clinical_df)
                logger.info(f"  Coverage after merge: {new_cov}")
        else:
            logger.warning(f"  Could not fetch supplementary data for {gse_id}")

    expr_tnbc, labels = filter_to_tnbc_with_labels(expr_df, clinical_df, gse_id)
    if expr_tnbc is None:
        return {"gse_id": gse_id, "success": False, "reason": "No TNBC+label samples"}

    return {"gse_id": gse_id, "success": True,
            "expr": expr_tnbc, "labels": labels, "probe_gene": probe_gene}

# ---- Main entry point --------------------------------------------------------

def download_all(geo_ids, raw_dir) -> tuple:
    all_expr, all_labels, all_batch, probe_maps, failed = {}, {}, {}, {}, []

    for gse_id in geo_ids:
        result = process_one_dataset(gse_id, raw_dir)
        if not result["success"]:
            logger.warning(f"  *** {gse_id} FAILED: {result['reason']} ***")
            failed.append(gse_id)
            continue
        all_expr[gse_id]   = result["expr"]
        all_labels.update(result["labels"].to_dict())
        probe_maps[gse_id] = result["probe_gene"]
        for gsm_id in result["expr"].columns:
            all_batch[gsm_id] = gse_id

    if not all_expr:
        raise RuntimeError("ALL datasets failed. Check logs above.")

    if failed:
        logger.warning(f"\n  Datasets skipped: {failed}")

    logger.info("\n=== ALIGNING PROBES ===")
    probe_sets    = [set(df.index) for df in all_expr.values()]
    common_probes = set.intersection(*probe_sets)
    logger.info(f"  Common probes across {len(all_expr)} datasets: {len(common_probes)}")

    combined_expr = pd.concat(
        [df.loc[list(common_probes)] for df in all_expr.values()], axis=1
    ).loc[:, lambda df: ~df.columns.duplicated()]

    labels_series = pd.Series(all_labels, name="pcr", dtype=int)
    batch_series  = pd.Series(all_batch,  name="batch")

    common_samples = combined_expr.columns.intersection(labels_series.index)
    combined_expr  = combined_expr[common_samples]
    labels_series  = labels_series[common_samples]
    batch_series   = batch_series[common_samples]

    logger.info("\n=== DOWNLOAD COMPLETE ===")
    logger.info(f"  Matrix: {combined_expr.shape[0]} probes x {combined_expr.shape[1]} samples")
    logger.info(f"  pCR=1: {(labels_series==1).sum()}, RD=0: {(labels_series==0).sum()}")
    logger.info(f"  pCR rate: {(labels_series==1).mean()*100:.1f}%")
    for ds, n in batch_series.value_counts().items():
        ds_labels = labels_series[batch_series == ds]
        logger.info(f"  {ds}: {n} samples (pCR={int((ds_labels==1).sum())} "
                   f"RD={int((ds_labels==0).sum())})")

    return combined_expr, labels_series, batch_series, probe_maps
