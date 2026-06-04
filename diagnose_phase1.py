"""
diagnose_phase1.py
==================
Inspects raw GEO metadata for each dataset to find:
  1. What column names encode receptor status (ER/PR/HER2)
  2. What column names encode pCR label
  3. How many samples pass each filter stage
  4. Why datasets are getting dropped

Run from TNBC-DT project root (venv or conda — see docs/STARTUP_GUIDE.md):
  python diagnose_phase1.py

This produces a report you can paste to Claude.
DO NOT proceed to Phase 2 until this is resolved.
"""

import os, sys, logging
import pandas as pd
import GEOparse

logging.basicConfig(level=logging.WARNING)  # quiet GEOparse noise
logger = logging.getLogger("diagnose")
logger.setLevel(logging.INFO)

GEO_IDS  = ["GSE25055", "GSE25065", "GSE20194", "GSE20271"]
RAW_DIR  = "data/raw"

SEP = "="*70


def inspect_dataset(gse_id: str) -> None:
    print(f"\n{SEP}")
    print(f"DATASET: {gse_id}")
    print(SEP)

    dest = os.path.join(RAW_DIR, gse_id)
    os.makedirs(dest, exist_ok=True)

    try:
        gse = GEOparse.get_GEO(geo=gse_id, destdir=dest, silent=True)
    except Exception as e:
        print(f"  ERROR loading {gse_id}: {e}")
        return

    gsm_names = list(gse.gsms.keys())
    print(f"\n  Total samples in GEO: {len(gsm_names)}")

    # ── Inspect first 3 samples for metadata structure ────────────────────
    print(f"\n  --- RAW METADATA (first 3 samples) ---")
    for gsm_name in gsm_names[:3]:
        gsm = gse.gsms[gsm_name]
        print(f"\n  [{gsm_name}]")
        for key, val in gsm.metadata.items():
            v = val[0] if isinstance(val, list) and val else val
            # Only print fields likely to contain clinical info
            if any(kw in key.lower() for kw in
                   ["characteristic", "title", "source", "description",
                    "relation", "treatment", "protocol"]):
                print(f"    {key}: {v}")

    # ── Collect ALL unique characteristic keys and sample values ──────────
    print(f"\n  --- ALL UNIQUE CHARACTERISTIC KEYS ---")
    char_keys = {}
    pcr_candidates = {}
    er_candidates  = {}

    for gsm_name, gsm in gse.gsms.items():
        for key, val in gsm.metadata.items():
            v = str(val[0] if isinstance(val, list) and val else val).strip()

            if "characteristic" not in key.lower():
                continue

            # Parse "key: value" format
            if ": " in v:
                ckey, cval = v.split(": ", 1)
                ckey = ckey.strip().lower()
                cval = cval.strip().lower()

                # Track all unique values per characteristic key
                if ckey not in char_keys:
                    char_keys[ckey] = set()
                char_keys[ckey].add(cval)

                # Flag keys that might encode pCR
                if any(kw in ckey for kw in ["pcr", "response", "path",
                                              "chemo", "treatment"]):
                    if ckey not in pcr_candidates:
                        pcr_candidates[ckey] = set()
                    pcr_candidates[ckey].add(cval)

                # Flag keys that might encode receptor status
                if any(kw in ckey for kw in ["er", "estrogen", "pr",
                                              "progesterone", "her2",
                                              "erbb", "receptor"]):
                    if ckey not in er_candidates:
                        er_candidates[ckey] = set()
                    er_candidates[ckey].add(cval)

    print(f"\n  All characteristic keys found ({len(char_keys)} unique):")
    for k, vals in sorted(char_keys.items()):
        # Show up to 6 unique values
        vals_list = sorted(list(vals))[:6]
        suffix = "..." if len(vals) > 6 else ""
        print(f"    '{k}': {vals_list}{suffix}  (n_unique={len(vals)})")

    if pcr_candidates:
        print(f"\n  *** LIKELY pCR KEYS ***")
        for k, vals in pcr_candidates.items():
            print(f"    '{k}': {sorted(vals)}")
    else:
        print(f"\n  *** NO OBVIOUS pCR KEYS FOUND ***")
        print(f"  Check the characteristics above manually.")

    if er_candidates:
        print(f"\n  *** LIKELY RECEPTOR STATUS KEYS ***")
        for k, vals in er_candidates.items():
            print(f"    '{k}': {sorted(vals)}")
    else:
        print(f"\n  *** NO OBVIOUS RECEPTOR STATUS KEYS FOUND ***")

    # ── Check expression table availability ────────────────────────────────
    print(f"\n  --- EXPRESSION TABLE CHECK ---")
    n_with_data = 0
    n_empty     = 0
    for gsm_name, gsm in gse.gsms.items():
        if gsm.table is not None and len(gsm.table) > 0:
            n_with_data += 1
        else:
            n_empty += 1
    print(f"  Samples with expression data: {n_with_data}")
    print(f"  Samples with empty table    : {n_empty}")

    if n_with_data > 0:
        # Show shape of first non-empty sample
        for gsm_name, gsm in gse.gsms.items():
            if gsm.table is not None and len(gsm.table) > 0:
                print(f"  Expression table columns: {list(gsm.table.columns)}")
                print(f"  Expression table rows   : {len(gsm.table)}")
                break


def main():
    print("\n" + SEP)
    print("TNBC-DT Phase 1 DIAGNOSTIC REPORT")
    print(SEP)
    print("Inspecting raw GEO metadata for all 4 datasets.")
    print("This uses cached downloads — should be fast.\n")

    for gse_id in GEO_IDS:
        inspect_dataset(gse_id)

    print(f"\n{SEP}")
    print("DIAGNOSTIC COMPLETE")
    print(SEP)
    print("\nCopy ALL output above and paste it to Claude.")
    print("Do not proceed to Phase 2 until Claude has reviewed this.\n")


if __name__ == "__main__":
    main()
