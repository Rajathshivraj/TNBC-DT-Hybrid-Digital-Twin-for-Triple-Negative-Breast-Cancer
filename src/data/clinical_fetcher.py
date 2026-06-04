"""
clinical_fetcher.py  (v2)
=========================
Downloads and parses supplementary clinical annotation files from GEO FTP.
Handles: .txt/.csv/.tsv (plain or gzipped), .xls.gz, .xlsx.gz, .xls, .xlsx

Only used when sample metadata (characteristics_ch1) lacks clinical variables.
Currently needed for: GSE20194 (has MDACC_Sample_Info.xls.gz on FTP).

Called by geo_downloader.py.
"""

import os, io, re, gzip, logging, requests
import pandas as pd

logger = logging.getLogger(__name__)

GEO_FTP_HTTPS = "https://ftp.ncbi.nlm.nih.gov/geo/series"

SKIP_KEYWORDS = ["normalized","matrix","expression","raw","cel",
                 "signal","probe","rma","mas5","processed"]

# Extensions we will attempt to parse as clinical tables
CLINICAL_EXTENSIONS = {
    ".txt", ".txt.gz", ".csv", ".csv.gz",
    ".tsv", ".tsv.gz", ".tab", ".tab.gz",
    ".xls", ".xls.gz", ".xlsx", ".xlsx.gz",
}


def geo_prefix(gse_id):
    n = int(re.sub(r"[^0-9]", "", gse_id))
    return f"GSE{n // 1000}nnn"


def list_supplementary_files(gse_id):
    prefix = geo_prefix(gse_id)
    url = f"{GEO_FTP_HTTPS}/{prefix}/{gse_id}/suppl/"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        files = re.findall(r'href="([^"?/][^"]*)"', resp.text)
        return [f for f in files if "." in f and f != "../"
                and not f.startswith("http") and not f.endswith(".html")]
    except Exception as e:
        logger.warning(f"  {gse_id}: cannot list suppl files — {e}")
        return []


def download_file(gse_id, filename, destdir):
    prefix = geo_prefix(gse_id)
    url = f"{GEO_FTP_HTTPS}/{prefix}/{gse_id}/suppl/{filename}"
    local = os.path.join(destdir, filename)
    if os.path.exists(local) and os.path.getsize(local) > 0:
        logger.info(f"    cached: {filename}")
        return local
    try:
        logger.info(f"    downloading: {filename}")
        r = requests.get(url, timeout=120, stream=True)
        r.raise_for_status()
        with open(local, "wb") as f:
            for chunk in r.iter_content(65536):
                f.write(chunk)
        logger.info(f"    saved {filename} ({os.path.getsize(local)/1024:.1f} KB)")
        return local
    except Exception as e:
        logger.warning(f"    failed: {filename} — {e}")
        return None


def read_excel_gzipped(path):
    """Read a gzip-compressed Excel file (.xls.gz or .xlsx.gz)."""
    try:
        with gzip.open(path, "rb") as gz:
            raw = gz.read()
        # Determine engine based on original extension
        fname = path.lower()
        if fname.endswith(".xls.gz") or fname.endswith(".xls"):
            engine = "xlrd"
        else:
            engine = "openpyxl"
        df = pd.read_excel(io.BytesIO(raw), engine=engine)
        return df
    except Exception as e:
        logger.debug(f"  read_excel_gzipped failed: {e}")
        return None


def read_plain_excel(path):
    """Read an uncompressed Excel file."""
    try:
        fname = path.lower()
        engine = "xlrd" if fname.endswith(".xls") else "openpyxl"
        df = pd.read_excel(path, engine=engine)
        return df
    except Exception as e:
        logger.debug(f"  read_plain_excel failed: {e}")
        return None


def read_text_file(path):
    """Read a plain or gzipped text/CSV/TSV file."""
    try:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="latin-1", errors="replace") as f:
            raw = f.read()
        lines = [l for l in raw.splitlines() if not l.startswith("!")]
        content = "\n".join(lines)
        for sep in ["\t", ","]:
            try:
                df = pd.read_csv(io.StringIO(content), sep=sep,
                                 low_memory=False, na_values=["NA","N/A","","nan"])
                if df.shape[1] > 1 and df.shape[0] > 2:
                    return df
            except Exception:
                continue
        return None
    except Exception as e:
        logger.debug(f"  read_text_file failed: {e}")
        return None


def read_any_file(path):
    """Try all readers in appropriate order."""
    p = path.lower()
    if p.endswith(".xls.gz") or p.endswith(".xlsx.gz"):
        return read_excel_gzipped(path)
    elif p.endswith(".xls") or p.endswith(".xlsx"):
        return read_plain_excel(path)
    else:
        return read_text_file(path)


def detect_clinical_columns(df):
    """Map standard clinical variable names to actual DataFrame columns.
    Handles GEO-style names like 'characteristics: ER_status', 'Sample name', etc.
    """
    mapping = {}
    # Normalize: lowercase, spaces/dots/dashes to underscore, colons to underscore
    def norm(s):
        return (s.lower()
                .replace(" ", "_").replace(".", "_").replace("-", "_")
                .replace(":", "_"))

    cols_norm = {norm(c): c for c in df.columns}

    def find_exact(keywords, key):
        for kw in keywords:
            if kw in cols_norm and key not in mapping:
                mapping[key] = cols_norm[kw]
                return True
        return False

    def find_contains(patterns, key):
        """Find column whose normalized name contains any of the patterns."""
        if key in mapping:
            return True
        for col_norm, col_orig in cols_norm.items():
            if any(p in col_norm for p in patterns):
                mapping[key] = col_orig
                return True
        return False

    # Sample ID: prefer 'Sample name', 'sample_name', 'title', etc.
    find_exact(["sample_name", "sample_id", "sampleid", "sample", "patient_id",
                "case_id", "subject", "accession", "geo_accession"], "sample_id")
    if "sample_id" not in mapping:
        find_contains(["sample_name", "sample_id", "sample_name", "patient_id"], "sample_id")

    # ER, PR, HER2, pCR: exact match first, then contains
    find_exact(["er_status", "er", "estrogen_receptor", "esr1_status",
                "estrogen_receptor_status", "er_ihc"], "er")
    find_contains(["er_status", "er_receptor", "characteristics_er"], "er")

    find_exact(["pr_status", "pr", "progesterone_receptor",
                "progesterone_receptor_status", "pgr"], "pr")
    find_contains(["pr_status", "pr_receptor", "characteristics_pr"], "pr")

    find_exact(["her2_status", "her2", "erbb2", "her_2",
                "her2_final_status", "her2_fish"], "her2")
    find_contains(["her2", "her_2", "erbb2"], "her2")

    find_exact(["pcr", "pcr_rd", "path_response", "pathologic_response",
                "chemotherapy_response", "response", "pcr_or_rd",
                "treatment_response", "pcr_status", "pcr_outcome",
                "path_cr", "pathological_response"], "pcr")
    find_contains(["pcr_vs_rd", "pcr_rd", "path_response", "pcr_status",
                   "pathologic_response", "characteristics_pcr"], "pcr")

    return mapping


def parse_receptor_neg(series):
    """True = receptor negative, False = positive, None = unknown."""
    result = pd.Series(index=series.index, dtype=object)
    for idx, val in series.astype(str).str.lower().str.strip().items():
        if any(t in val for t in ["negative","neg"]) or val in {"-","0","false","no"}:
            result[idx] = True
        elif any(t in val for t in ["positive","pos","ampl"]) or val in {"+","1","true","yes","2+","3+"}:
            result[idx] = False
    return result


def parse_pcr_label(series):
    """1 = pCR, 0 = RD, NaN = unknown."""
    result = pd.Series(index=series.index, dtype=object)
    pcr_pos = {"pcr","1","yes","true","complete response","cr","path cr",
               "pcr (path cr)","pathologic complete response"}
    pcr_neg = {"rd","0","no","false","residual disease","residual",
               "nr","not pcr","no pcr","non-pcr"}
    for idx, val in series.astype(str).str.lower().str.strip().items():
        if val in pcr_pos or val.startswith("pcr"):
            result[idx] = 1
        elif val in pcr_neg or "resid" in val:
            result[idx] = 0
    return result.astype(float)


def fetch_clinical_annotations(gse_id, raw_dir):
    """
    Attempt to extract clinical annotations from GEO supplementary files.
    Returns DataFrame (indexed by sample_id string) with columns:
      er_neg, pr_neg, her2_neg, pcr
    or None if nothing useful found.
    """
    suppl_dir = os.path.join(raw_dir, gse_id, "supplementary")
    os.makedirs(suppl_dir, exist_ok=True)

    logger.info(f"\n  [{gse_id}] Fetching supplementary clinical data from GEO FTP...")
    all_files = list_supplementary_files(gse_id)
    logger.info(f"  Supplementary files found: {all_files}")

    if not all_files:
        logger.warning(f"  [{gse_id}] No supplementary files on FTP.")
        return None

    # Select candidate clinical files
    candidates = []
    for f in all_files:
        fl = f.lower()
        if any(kw in fl for kw in SKIP_KEYWORDS):
            continue
        full_ext = fl[fl.find("."):]  # e.g. ".xls.gz"
        if any(full_ext.endswith(e) for e in CLINICAL_EXTENSIONS):
            candidates.append(f)

    logger.info(f"  Candidate clinical files: {candidates}")

    for filename in candidates:
        local = download_file(gse_id, filename, suppl_dir)
        if not local:
            continue

        df = read_any_file(local)
        if df is None:
            logger.info(f"    Cannot parse {filename}")
            continue

        logger.info(f"    Parsed {filename}: shape={df.shape}, "
                    f"cols={list(df.columns[:12])}")

        col_map = detect_clinical_columns(df)
        logger.info(f"    Detected clinical columns: {col_map}")

        has_pcr = "pcr" in col_map
        has_rec = any(k in col_map for k in ["er","pr","her2"])

        if not has_pcr and not has_rec:
            logger.info(f"    No clinical variables in {filename}, skipping")
            continue

        # Build clinical DataFrame
        if col_map.get("sample_id") and col_map["sample_id"] in df.columns:
            df = df.set_index(col_map["sample_id"])
        df.index = df.index.astype(str).str.strip()

        clinical = pd.DataFrame(index=df.index)
        for field, col_out, parser in [
            ("er",  "er_neg",   parse_receptor_neg),
            ("pr",  "pr_neg",   parse_receptor_neg),
            ("her2","her2_neg", parse_receptor_neg),
            ("pcr", "pcr",      parse_pcr_label),
        ]:
            if field in col_map:
                clinical[col_out] = parser(df[col_map[field]])

        # Report
        for col in clinical.columns:
            logger.info(f"      {col}: {clinical[col].value_counts(dropna=False).to_dict()}")

        if len(clinical) > 0:
            return clinical

    logger.warning(f"  [{gse_id}] No usable clinical data in supplementary files.")
    return None