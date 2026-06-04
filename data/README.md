# Data directory (local only)

These paths are **not** stored in Git (see root `.gitignore`):

| Path | Purpose |
|------|---------|
| `raw/` | GEO downloads (if not using legacy mode) |
| `legacy/` | Pre-extracted `*_expression.csv` / `*_clinical.csv` per `config/config.yaml` |
| `processed/*.parquet` | Large matrices — regenerate with `run_phase1.py` / `run_phase2.py` |

Small CSVs under `processed/` may still be tracked if present. **Regenerate** the full pipeline after clone:

```bash
# Place legacy CSVs in data/legacy/GSE20194/ and data/legacy/GSE20271/ (see TNBC_DT_COMPLETE_GUIDE.md)
python run_phase1.py
python run_phase2.py
```
