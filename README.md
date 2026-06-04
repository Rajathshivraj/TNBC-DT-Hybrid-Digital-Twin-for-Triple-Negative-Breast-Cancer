# TNBC-DT

**Triple-Negative Breast Cancer Digital Twin** — genomic + mechanistic modelling for neoadjuvant chemotherapy **pCR** prediction (GEO cohorts **GSE20271**, **GSE20194**).

## Quick start (environment)

**Option 1 — `venv` (built-in, no Conda):**

```powershell
cd TNBC-DT
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate           # macOS / Linux
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Option 2 — Conda:**

```bash
conda create -n tnbc_dt python=3.11 -y
conda activate tnbc_dt
pip install -r requirements.txt
```

→ Full step-by-step instructions (Windows `cmd`, troubleshooting, Mamba): **[docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md)**

## Run

```bash
python run_phase1.py   # data pipeline
python run_phase2.py   # mechanistic features
python run_phase3.py   # ML + ablation
python run_phase4.py   # figures + paper report
streamlit run dashboard/app.py
```

## Documentation

| Doc | Purpose |
|-----|---------|
| [docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md) | **Setup:** venv + conda |
| [TNBC_DT_COMPLETE_GUIDE.md](TNBC_DT_COMPLETE_GUIDE.md) | Full methodology |
| [docs/TNBC_DT_MANUSCRIPT_CONTEXT.md](docs/TNBC_DT_MANUSCRIPT_CONTEXT.md) | Paper / manuscript context |
| [outputs/RESEARCH_OUTPUTS.md](outputs/RESEARCH_OUTPUTS.md) | Results paths, sample CSV |

## Git / repo size

Large paths are **not** committed (see **`.gitignore`**): `data/raw/`, `data/legacy/`, `old/`, `*.parquet`, trained `*.pkl`, `outputs/figures/`, etc. After `git clone`, add legacy CSVs locally and run **`run_phase1.py`–`run_phase3.py`** to regenerate data and models. See **`data/README.md`**.

## Config

- **`config/config.yaml`** — datasets, feature selection, model CV settings  
- Set **`datasets.use_legacy: true`** and place legacy GEO CSVs under **`data/legacy/`** to skip re-download (see guide).

## License / citation

Add your license and citation text as appropriate for your publication.
