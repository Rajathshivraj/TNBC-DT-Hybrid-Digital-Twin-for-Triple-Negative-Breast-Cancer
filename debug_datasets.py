"""
debug_datasets.py
=================
Targeted debug for GSE20194 and GSE58812 only.
Shows exactly why each dataset is failing.

Run from TNBC-DT root:
    python debug_datasets.py
"""
import os, sys, io, gzip, logging
import pandas as pd
import GEOparse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
sys.path.insert(0, "src")

RAW_DIR = "data/raw"
SEP = "="*60


# ── GSE20194 ───────────────────────────────────────────────────────────────────
def debug_gse20194():
    print(f"\n{SEP}\nGSE20194 DEBUG\n{SEP}")
    dest = os.path.join(RAW_DIR, "GSE20194")
    os.makedirs(dest, exist_ok=True)

    # 1. Load GEO object
    print("\n[1] Loading GEOparse object...")
    try:
        gse = GEOparse.get_GEO("GSE20194", destdir=dest, silent=True)
        print(f"  OK — {len(gse.gsms)} samples, platforms: {list(gse.gpls.keys())}")
    except Exception as e:
        print(f"  FAILED: {e}")
        return

    # 2. Check platform gene symbol column
    print("\n[2] Platform annotation columns:")
    for gpl_name, gpl in gse.gpls.items():
        if gpl.table is not None:
            print(f"  {gpl_name}: {list(gpl.table.columns[:10])}")

    # 3. Check first 3 sample metadata
    print("\n[3] First 3 sample metadata:")
    for gsm_name in list(gse.gsms.keys())[:3]:
        gsm = gse.gsms[gsm_name]
        print(f"\n  [{gsm_name}]")
        for k, v in gsm.metadata.items():
            val = v[0] if isinstance(v, list) else v
            if any(kw in k.lower() for kw in
                   ["char","title","source","description","relation"]):
                print(f"    {k}: {val}")

    # 4. Parse supplementary xls.gz
    print("\n[4] Parsing GSE20194_MDACC_Sample_Info.xls.gz:")
    xls_gz = os.path.join(dest, "supplementary",
                          "GSE20194_MDACC_Sample_Info.xls.gz")

    if not os.path.exists(xls_gz):
        print("  File not downloaded yet — downloading now...")
        import requests, re
        n = int(re.sub(r"[^0-9]","","GSE20194"))
        prefix = f"GSE{n//1000}nnn"
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/GSE20194/suppl/GSE20194_MDACC_Sample_Info.xls.gz"
        os.makedirs(os.path.dirname(xls_gz), exist_ok=True)
        r = requests.get(url, timeout=60)
        with open(xls_gz, "wb") as f:
            f.write(r.content)
        print(f"  Downloaded ({os.path.getsize(xls_gz)/1024:.1f} KB)")

    try:
        with gzip.open(xls_gz, "rb") as gz:
            raw = gz.read()
        print(f"  Decompressed size: {len(raw)/1024:.1f} KB")

        # Try xlrd first (xls format)
        try:
            df = pd.read_excel(io.BytesIO(raw), engine="xlrd")
            print(f"  xlrd read OK: shape={df.shape}")
            print(f"  Columns: {list(df.columns)}")
            print(f"\n  First 3 rows:")
            print(df.head(3).to_string())
        except Exception as e1:
            print(f"  xlrd failed: {e1}")
            try:
                df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
                print(f"  openpyxl read OK: shape={df.shape}")
                print(f"  Columns: {list(df.columns)}")
            except Exception as e2:
                print(f"  openpyxl also failed: {e2}")

    except Exception as e:
        print(f"  FAILED to open xls.gz: {e}")


# ── GSE58812 ───────────────────────────────────────────────────────────────────
def debug_gse58812():
    print(f"\n{SEP}\nGSE58812 DEBUG\n{SEP}")
    dest = os.path.join(RAW_DIR, "GSE58812")
    os.makedirs(dest, exist_ok=True)

    print("\n[1] Loading GEOparse object (this may download ~50MB)...")
    try:
        gse = GEOparse.get_GEO("GSE58812", destdir=dest, silent=True)
        print(f"  OK — {len(gse.gsms)} samples, platforms: {list(gse.gpls.keys())}")
    except Exception as e:
        print(f"  FAILED: {e}")
        return

    # Platform check
    print("\n[2] Platform annotation columns:")
    for gpl_name, gpl in gse.gpls.items():
        if gpl.table is not None:
            print(f"  {gpl_name}: {list(gpl.table.columns[:10])}")

    # Sample metadata
    print("\n[3] First 5 sample metadata (characteristics only):")
    for gsm_name in list(gse.gsms.keys())[:5]:
        gsm = gse.gsms[gsm_name]
        chars = {k: v for k, v in gsm.metadata.items()
                 if "characteristic" in k.lower()}
        print(f"\n  [{gsm_name}]")
        for k, v in chars.items():
            val = v[0] if isinstance(v, list) else v
            print(f"    {k}: {val}")

    # Check for pCR label in all samples
    print("\n[4] Scanning all samples for pCR/response labels...")
    pcr_keys_found = set()
    for gsm_name, gsm in gse.gsms.items():
        for k, v in gsm.metadata.items():
            if "characteristic" not in k.lower():
                continue
            val = str(v[0] if isinstance(v, list) else v).lower()
            if any(kw in val for kw in ["pcr","response","path","chemo"]):
                if ": " in val:
                    ckey = val.split(": ")[0].strip()
                    pcr_keys_found.add(ckey)

    if pcr_keys_found:
        print(f"  Found potential pCR keys: {pcr_keys_found}")
        # Show sample values
        for gsm_name, gsm in list(gse.gsms.items())[:10]:
            for k, v in gsm.metadata.items():
                if "characteristic" not in k.lower():
                    continue
                val = str(v[0] if isinstance(v, list) else v)
                if ": " in val:
                    ckey = val.split(": ")[0].strip().lower()
                    if ckey in pcr_keys_found:
                        print(f"    {gsm_name}: '{val}'")
                        break
    else:
        print("  NO pCR-related keys found in any sample metadata")

    # Supplementary files
    print("\n[5] Supplementary files on FTP:")
    import requests, re
    n = int(re.sub(r"[^0-9]","","GSE58812"))
    prefix = f"GSE{n//1000}nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/GSE58812/suppl/"
    try:
        r = requests.get(url, timeout=20)
        files = re.findall(r'href="([^"?/][^"]*)"', r.text)
        files = [f for f in files if "." in f and f != "../"]
        for f in files:
            print(f"  {f}")
    except Exception as e:
        print(f"  FTP check failed: {e}")


if __name__ == "__main__":
    debug_gse20194()
    debug_gse58812()
    print(f"\n{SEP}\nDEBUG COMPLETE — paste ALL output to Claude\n{SEP}")
