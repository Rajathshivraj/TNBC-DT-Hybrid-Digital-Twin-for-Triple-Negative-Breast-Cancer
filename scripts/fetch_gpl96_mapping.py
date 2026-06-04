"""
fetch_gpl96_mapping.py
======================
One-time script to fetch GPL96 (Affymetrix HG-U133A) probe-to-gene mapping
and save to config/gpl96_probe_gene.csv for use by legacy_loader.

Run: python scripts/fetch_gpl96_mapping.py
"""

import os
import re
import pandas as pd
import GEOparse

def main():
    config_dir = os.path.join(os.path.dirname(__file__), "..", "config")
    os.makedirs(config_dir, exist_ok=True)
    out_path = os.path.join(config_dir, "gpl96_probe_gene.csv")

    print("Fetching GPL96 (Affymetrix HG-U133A) from GEO...")
    dest = os.path.join(config_dir, "GPL96_cache")
    os.makedirs(dest, exist_ok=True)

    gpl = GEOparse.get_GEO(geo="GPL96", destdir=dest, silent=True)
    tbl = gpl.table

    gene_col = None
    for c in ["Gene Symbol", "GENE_SYMBOL", "gene_assignment", "Gene symbol", "Symbol"]:
        if c in tbl.columns:
            gene_col = c
            break
    if gene_col is None:
        raise RuntimeError(f"No gene column found. Columns: {list(tbl.columns)}")

    id_col = "ID" if "ID" in tbl.columns else tbl.columns[0]
    mapping = []
    for _, row in tbl[[id_col, gene_col]].iterrows():
        probe_id = str(row[id_col]).strip()
        gene_raw = str(row[gene_col]).strip()
        if not gene_raw or gene_raw in {"nan", "---", "", "N/A"}:
            continue
        gene = re.split(r"///|;|,", gene_raw)[0].strip()
        if gene:
            mapping.append({"probe_id": probe_id, "gene": gene})

    df = pd.DataFrame(mapping).drop_duplicates(subset=["probe_id"], keep="first")
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} probe->gene mappings to {out_path}")

if __name__ == "__main__":
    main()
