"""check_ftp.py — run with: python check_ftp.py"""
import requests, re

for gse_id in ["GSE25055", "GSE25065", "GSE20194"]:
    n = int(re.sub(r"[^0-9]", "", gse_id))
    prefix = f"GSE{n // 1000}nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse_id}/suppl/"
    print(f"\n{gse_id} ({url})")
    try:
        r = requests.get(url, timeout=20)
        # extract all href filenames
        files = re.findall(r'href="([^"?][^"]*?)"', r.text)
        files = [f for f in files if "." in f and f != "../"]
        for f in files:
            print(f"  {f}")
        if not files:
            print("  (no files listed — check URL manually)")
    except Exception as e:
        print(f"  ERROR: {e}")

# Also verify the new downloader import is active
print("\n--- geo_downloader.py import check ---")
with open("src/data/geo_downloader.py") as f:
    for i, line in enumerate(f, 1):
        if "clinical_fetcher" in line:
            print(f"  Line {i}: {line.rstrip()}")
