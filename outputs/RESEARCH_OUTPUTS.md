# TNBC-DT Research Paper Outputs

## Sample for Dashboard Testing

- **File:** `outputs/samples/sample_gene_expression_test.csv`
- **Format:** `gene,expression` (100 genes from feature-selected signature)
- **Use:** Upload in the Streamlit dashboard to test predictions
- **Regenerate:** `python scripts/create_sample_gene_csv.py`

---

## Results (for Paper)

| File | Description |
|------|-------------|
| `outputs/results/PAPER_RESULTS.md` | Full report: dataset stats, ablation table, DeLong p-value, confusion matrices, numbers for abstract |
| `outputs/results/ablation_table.csv` | Ablation metrics as CSV (AUC, CI, sensitivity, specificity, etc.) |
| `outputs/results/phase3_ablation.json` | Raw ablation results (JSON) |
| `outputs/results/phase3_oof_probs.npz` | Out-of-fold probabilities for ROC curves |

**To get full metrics** (sensitivity, specificity, ECE, confusion matrices): re-run `python run_phase3.py` then `python run_phase4.py`.

---

## Figures (Publication Quality, 300 dpi)

| Figure | PDF | PNG | Content |
|--------|-----|-----|---------|
| Fig 1 | `outputs/figures/fig1_architecture.pdf` | `.png` | System architecture diagram |
| Fig 2 | `outputs/figures/fig2_roc_curves.pdf` | `.png` | ROC curves with AUC and 95% CI |
| Fig 4 | `outputs/figures/fig4_trajectories.pdf` | `.png` | Tumour volume trajectories (pCR vs RD) |
| Fig 5 | `outputs/figures/fig5_case_study.pdf` | `.png` | Case study: feedback loop with cycle 2/4 checkpoints |

Fig 3 (SHAP beeswarm) requires `xgboost<3`; generate separately if needed.

---

## Quick Commands

```bash
# Create sample CSV for dashboard
python scripts/create_sample_gene_csv.py

# Generate figures + paper report
python run_phase4.py

# Regenerate full metrics (optional; then re-run phase 4)
python run_phase3.py
```

---

## Paper writing (AI prompts)

| File | Use |
|------|-----|
| `docs/TNBC_DT_MANUSCRIPT_CONTEXT.md` | **Full project reference** for Claude (phases, methods, results, limitations) — attach to any manuscript workflow |
| `docs/PROMPT_GEMINI_DEEP_RESEARCH.md` | Paste into **Gemini Deep Research** → save output as e.g. `docs/GEMINI_REFERENCES.md` |
| `docs/PROMPT_CLAUDE_WRITE_PAPER.md` | Paste into **Claude** with attachments: Gemini output, manuscript context, `PAPER_RESULTS.md`, `ablation_table.csv`, optional guide & figures |

---

## Dashboard

```bash
streamlit run dashboard/app.py
```

Enhanced UI: cohort pie/bar charts, ablation AUC bar + donut, prediction pies and trajectory plot.
