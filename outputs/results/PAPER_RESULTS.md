# TNBC-DT: Paper Results Report
*Generated 2026-03-22 20:47*

> **Note:** Re-run `python run_phase3.py` to populate sensitivity, specificity, ECE, and confusion matrices.

---

## 1. Dataset Statistics

| Metric | Value |
|--------|-------|
| Total TNBC samples | 130 |
| pCR (responders) | 38 |
| RD (non-responders) | 92 |
| pCR rate | 29.2% |

### By dataset

| Dataset | N | pCR | RD |
|---------|---|-----|-----|
| GSE20271 | 59 | 13 | 46 |
| GSE20194 | 71 | 25 | 46 |

---

## 2. Ablation Study (Table for Paper)

| Model variant | AUC | 95% CI | Sensitivity | Specificity | Precision | F1 | Brier | ECE |
|---------------|-----|--------|-------------|-------------|-----------|-----|-------|-----|
| genomic only | 0.8826 | [0.8132–0.9341] | 0.7632 | 0.8261 | 0.6444 | 0.6988 | 0.1301 | 0.6027 |
| mechanistic only | 0.6150 | [0.5086–0.6934] | 0.4737 | 0.6522 | 0.3600 | 0.4091 | 0.3099 | 0.5734 |
| genomic plus mech | 0.8888 | [0.8173–0.9351] | 0.7895 | 0.8370 | 0.6667 | 0.7229 | 0.1305 | 0.5900 |
| full | 0.8901 | [0.8119–0.9376] | 0.7632 | 0.8478 | 0.6744 | 0.7160 | 0.1230 | 0.6117 |

---

## 3. Statistical Significance

- **DeLong test** (full vs genomic-only): p = 0.3840

---

## 4. Confusion Matrices (threshold = 0.5)

### genomic only

|  | Predicted RD | Predicted pCR |
|--|--------------|---------------|
| Actual RD | 76 | 16 |
| Actual pCR | 9 | 29 |

### full

|  | Predicted RD | Predicted pCR |
|--|--------------|---------------|
| Actual RD | 78 | 14 |
| Actual pCR | 9 | 29 |

---

## 5. Figures Generated

- `outputs/figures/fig1_architecture.pdf` — System architecture
- `outputs/figures/fig2_roc_curves.pdf` — ROC curves (ablation)
- `outputs/figures/fig3_shap_beeswarm.pdf` — SHAP beeswarm (if xgboost<3)
- `outputs/figures/fig4_trajectories.pdf` — Tumour volume trajectories
- `outputs/figures/fig5_case_study.pdf` — Feedback loop case study

---

## 6. Numbers for Abstract/Results

```
Total TNBC patients: 130
pCR rate: 29.2%
Full system AUC: 0.8901 (95% CI: 0.8119–0.9376)
Sensitivity: 0.7632
Specificity: 0.8478
Brier score: 0.1230
ECE: 0.6117
```