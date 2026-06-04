# TNBC-DT: Complete Project Documentation for Manuscript Preparation

**Purpose:** This document is a **single, comprehensive reference** for drafting a peer-reviewed paper on **TNBC-DT** (Triple-Negative Breast Cancer Digital Twin). It consolidates **all phases**, **methods**, **implementation details**, **reported results**, **outputs**, **limitations**, and **reproducibility** information. Intended to be **attached to Claude (or similar)** alongside `outputs/results/PAPER_RESULTS.md`, reference lists, and figures.

**Version note:** Numerical results (AUC, counts) reflect the **pipeline state at documentation time**; re-running Phases 1–3 may yield small changes due to random seeds, library updates, or data path changes. Always cite values from the latest `outputs/results/phase3_ablation.json` and `outputs/results/PAPER_RESULTS.md` after a fresh run.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Scientific Background and Objectives](#2-scientific-background-and-objectives)
3. [High-Level System Architecture](#3-high-level-system-architecture)
4. [Data Sources and Ethics](#4-data-sources-and-ethics)
5. [Phase 0: Legacy Data Integration](#5-phase-0-legacy-data-integration)
6. [Phase 1: Data Foundation (Preprocessing & Feature Selection)](#6-phase-1-data-foundation-preprocessing--feature-selection)
7. [Phase 2: Mechanistic Layer](#7-phase-2-mechanistic-layer)
8. [Phase 3: Machine Learning, Ablation, Statistics](#8-phase-3-machine-learning-ablation-statistics)
9. [Phase 4: Figures and Paper Report](#9-phase-4-figures-and-paper-report)
10. [Phase 5: Streamlit Dashboard](#10-phase-5-streamlit-dashboard)
11. [Digital Twin Fusion (Runtime Behaviour)](#11-digital-twin-fusion-runtime-behaviour)
12. [Reported Results (Snapshot)](#12-reported-results-snapshot)
13. [Software Stack and Dependencies](#13-software-stack-and-dependencies)
14. [Reproducibility: Commands and File Map](#14-reproducibility-commands-and-file-map)
15. [Limitations and Future Work](#15-limitations-and-future-work)
16. [Suggested Paper Structure (Alignment)](#16-suggested-paper-structure-alignment)
17. [Appendix: Key Equations and Parameters](#appendix-key-equations-and-parameters)

---

## 1. Executive Summary

**TNBC-DT** is a computational framework to predict **pathologic complete response (pCR)** to **neoadjuvant chemotherapy (NAC)** in **triple-negative breast cancer (TNBC)**. It combines:

1. **Transcriptomic machine learning** — a **100-gene** signature selected via **t-test (FDR) ∩ RF importance ∩ Lasso**, trained with **XGBoost** under **stratified K-fold cross-validation**, with **SMOTE** on training folds to address class imbalance.
2. **Mechanistic modelling** — **Gompertzian** tumour growth with **chemotherapy-induced kill** linked to a simplified **AC–T** (anthracycline–cyclophosphamide → taxane) **pharmacokinetic/pharmacodynamic (PK/PD)** scaffold.
3. **Clinical subtype** — **Lehmann et al.–style** TNBC subtypes (BL1, BL2, M, MSL, IM, LAR) encoded as a categorical feature.
4. **Ablation study** — four input configurations: **genomic only**, **mechanistic only**, **genomic + mechanistic**, **full** (genomic + mechanistic + subtype).
5. **Statistical comparison** — **DeLong** test comparing **full** vs **genomic-only** ROC AUCs on the same out-of-fold predictions.

**Data** are drawn from public **GEO** microarray studies (**GSE20271**, **GSE20194**), harmonised with **batch correction (ComBat)** after probe-to-gene mapping (**GPL96** / Affymetrix U133A). Strict **ER−/PR−/HER2−** filtering defines TNBC.

---

## 2. Scientific Background and Objectives

### 2.1 Clinical context

- **TNBC** lacks hormone-receptor and HER2 targeting; **NAC** is standard in many settings, and **pCR** is a strong surrogate for long-term outcomes.
- **Heterogeneity** (e.g., molecular subtypes) and **limited sample sizes** in omics cohorts motivate **robust cross-validation** and **interpretable** combinations of **data-driven** and **mechanistic** models.

### 2.2 Project objectives (as implemented)

1. Build a **reproducible pipeline** from raw legacy GEO tables to **processed** expression, **labels**, and **100-gene** feature matrix.
2. Derive **patient-specific mechanistic features** from a **linked ODE + PK/PD** simulation.
3. Train and compare models in an **ablation** framework with **nested/OOF-style** evaluation (stacking of fold predictions).
4. Provide **fusion** logic (**digital twin**) for **interactive** use (dashboard) and **publication figures**.
5. Document **limitations** (retrospective data, platform effects, modest mechanistic-only performance, optional EKF not in main prediction path).

---

## 3. High-Level System Architecture

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    GEO[GSE20271 / GSE20194]
    Clin[Clinical: pCR, receptors]
  end

  subgraph p1 [Phase 1]
    P[Preprocess: log2, QN, probe-gene, ComBat]
    FS[Feature selection: t-test cap RF cap Lasso to 100 genes]
    L[Labels, batch, Lehmann subtypes]
  end

  subgraph p2 [Phase 2]
    ODE[Gompertz ODE + AC-T PK/PD]
    MF[mechanistic_features.parquet]
  end

  subgraph p3 [Phase 3]
    XGB[XGBoost + CV + SMOTE]
    ABL[Ablation: 4 variants]
    DL[DeLong test]
  end

  subgraph p4p5 [Phases 4-5]
    DT[Digital twin fusion]
    Figs[Figures + PAPER_RESULTS]
    Dash[Streamlit dashboard]
  end

  GEO --> P
  Clin --> P
  P --> FS --> L
  FS --> ODE --> MF
  FS --> XGB
  MF --> XGB
  L --> XGB
  XGB --> ABL --> DL
  ABL --> DT
  MF --> DT
  XGB --> Figs
  DT --> Dash
```

---

## 4. Data Sources and Ethics

| Aspect | Detail |
|--------|--------|
| **Studies** | **GSE20271**, **GSE20194** (both Affymetrix **GPL96**-based in this pipeline) |
| **Outcome** | **pCR** = 1, **RD** (residual disease) = 0 |
| **TNBC definition** | **ER−, PR−, HER2−** from clinical columns (string parsing for P/N, pos/neg, etc.) |
| **Ethics** | Retrospective **public** data; **no** patient identifiers in code outputs; suitable for methods paper with standard GEO acknowledgement |
| **Batch** | Dataset ID per sample (`GSE20271` vs `GSE20194`) for ComBat and reporting |

---

## 5. Phase 0: Legacy Data Integration

### 5.1 Rationale

To avoid repeated GEO downloads and to reuse validated CSV extractions, the project supports **`datasets.use_legacy: true`** in `config/config.yaml`, reading from **`data/legacy/<GSE...>/`**.

### 5.2 Expected files

- `GSE20271_expression.csv` — probes × samples  
- `GSE20271_clinical.csv` — sample IDs, `pcr or rd`, receptor columns  
- `GSE20194_expression.csv`, `GSE20194_clinical.csv` — including `pcr_vs_rd`, `er_status`, etc.

### 5.3 Legacy loader (`src/data/legacy_loader.py`)

- Parses **pCR** and **receptor** fields with tolerant string rules (`PCR_POS`, `PCR_NEG`, `REC_NEG`, `REC_POS` sets).
- Maps **probe IDs** → **gene symbols** using **`config/gpl96_probe_gene.csv`** (from `scripts/fetch_gpl96_mapping.py` if missing).
- Returns combined expression and aligned labels/batch compatible with **`preprocessor.py`**.

### 5.4 Configuration

```yaml
# config/config.yaml (excerpt)
datasets:
  geo_ids: [GSE20271, GSE20194]
  use_legacy: true
  legacy_dir: data/legacy
```

---

## 6. Phase 1: Data Foundation (Preprocessing & Feature Selection)

**Entry point:** `run_phase1.py`  
**Config keys:** `preprocessing`, `feature_selection`, `datasets.processed_dir`

### 6.1 Preprocessing (`src/data/preprocessor.py`)

| Step | Description |
|------|-------------|
| **Log2** | If max expression > threshold (`log2_threshold: 100`), apply **log2(x+1)**; else assume already log-scale |
| **Quantile normalisation** | **Per batch** (per dataset), force each sample’s distribution to the mean quantile profile |
| **Probe → gene** | Collapse to gene symbols; **one probe per gene** (e.g., highest **IQR** across samples) |
| **ComBat** | **pyComBat** batch correction across studies using batch labels |

**Outputs (typical):** `raw_combined.parquet`, `combat_corrected.parquet`, and downstream gene-level tables.

### 6.2 Feature selection (`src/data/feature_selector.py`)

| Stage | Method |
|-------|--------|
| **1** | **Welch t-test** pCR vs RD, **Benjamini–Hochberg FDR** < `ttest_fdr` (e.g., 0.05) |
| **2** | **Random Forest** importance / RFE-style reduction to **`rfe_n_features`** (e.g., 500) |
| **3** | **Lasso** logistic regression (sparse set) |
| **Final** | **Intersection** of the three → approximately **`final_n_genes`** (100) |

**Biology checks:** Known TNBC gene lists (`KNOWN_TNBC_GENES`) used for logging/validation; preference for interpretable symbols in top genes.

**Subtyping:** **Lehmann 2011**-style centroid correlation (implementation in feature selector module) → `lehmann_subtypes.csv`.

### 6.3 Phase 1 artefacts (under `data/processed/`)

| File | Role |
|------|------|
| `combat_corrected.parquet` | Gene × sample expression (batch corrected) |
| `feature_selected_100gene.parquet` | 100 genes × samples (model input) |
| `100_gene_signature.csv` | Ordered list of gene symbols |
| `labels_aligned.csv` | Sample ID → pCR (1) / RD (0) |
| `batch_aligned.csv` | Sample ID → dataset name |
| `lehmann_subtypes.csv` | Subtype label per sample |

---

## 7. Phase 2: Mechanistic Layer

**Entry point:** `run_phase2.py`  
**Core modules:** `src/mechanistic/tumor_growth.py`, `src/mechanistic/pk_pd_model.py`, `src/mechanistic/feedback_updater.py`

### 7.1 Patient simulation

For each sample:

1. **Z-score** gene expression per gene (across cohort) for numerical stability in **growth** and **drug sensitivity** maps.
2. **`simulate_patient(gene_expression, proliferation_genes)`** integrates the **Gompertz ODE** with time-varying **drug concentration** `C(t)` from **AC–T** PK model.

### 7.2 Gompertz ODE (conceptual)

- **Growth:** \( \frac{dV}{dt} = r V \ln\frac{K}{V} - \delta(t) V \)
- **Kill term** \(\delta(t)\): depends on **PK/PD** (Michaelis–Menten–style saturation):  
  \(\delta \propto \delta_{\max} \cdot C/(IC_{50}+C)\)
- **Parameters from expression:**  
  - **\(r\)** from **proliferation genes** (e.g., MKI67, TOP2A), clipped.  
  - **\(IC_{50}\)**, **\(\delta_{\max}\)** from **BRCA1** / **TOP2A**-linked maps (see source).

### 7.3 PK/PD (`pk_pd_model.py`)

- **Doxorubicin** (AC phase, days 0–84): sum of exponential terms per cycle (`DOXO_PARAMS`: dose, α, β, cycle interval, 4 cycles).
- **Paclitaxel** (T phase, from ~day 84): weekly dosing model (`PACLI_PARAMS`).
- **`ac_t_concentration(t)`** returns AC-phase doxorubicin proxy before switch, then paclitaxel after.

### 7.4 Mechanistic feature vector (saved per patient)

Columns in **`mechanistic_features.parquet`** include (non-exhaustive):

- `simulated_pCR_probability` — mapping from final volume / response ratio to a probability  
- `V_at_cycle2`, `V_at_cycle4` — tumour volume at approximate cycle landmarks  
- `growth_rate_r`, `ic50_patient`, `delta_max_patient`  
- `proliferation_score`, `dna_repair_score`, `immune_score` — mean z-scores of gene sets from `config.yaml` **`known_biology`**

**Phase 2 sanity check:** Logged **AUC** of `simulated_pCR_probability` alone vs labels; if **< 0.55**, a warning is emitted (mechanistic layer is weak in isolation—expected in ablation).

### 7.5 Extended Kalman Filter (EKF)

**`feedback_updater.py`** implements **FilterPy**-based EKF scaffolding (`create_patient_ekf`, `update_with_cycle_measurement`). This supports **conceptual** mid-treatment updates and **Figure 5** narrative; the **main Phase 3 pipeline** does **not** require EKF for training or OOF predictions.

---

## 8. Phase 3: Machine Learning, Ablation, Statistics

**Entry point:** `run_phase3.py`  
**Core module:** `src/models/ensemble.py`  
**Tests:** `src/utils/statistical_tests.py` (`delong_test`)

### 8.1 Feature matrices

Let \(n\) = samples, **100** genomic features, **9** mechanistic columns (as produced in Phase 2), **1** subtype integer.

| Variant | Shape / composition |
|---------|---------------------|
| `genomic_only` | \((n, 100)\) |
| `mechanistic_only` | \((n, 9)\) |
| `genomic_plus_mech` | \((n, 109)\) |
| `full` | \((n, 110)\) = genomic + mechanistic + **tnbc_subtype** |

### 8.2 Model

- **Classifier:** **XGBoost** (`XGBClassifier`) with **scale_pos_weight** = \(N_{\text{RD}}/N_{\text{pCR}}\) (majority:negative / minority:positive ratio).
- **Hyperparameters (code):** `n_estimators=500`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="auc"`, `random_state=seed`.

**Note:** `ensemble.py` defines a richer **`get_models()`** (RF, GBM, SVM, LR stacking); **`run_phase3.py` uses XGBoost only** for the ablation and the saved **`best_model.pkl`**.

### 8.3 Cross-validation and resampling

- **StratifiedKFold** with **`n_splits`** from config (default **5**), shuffled, fixed seed.
- **SMOTE** (`imblearn`) on **training fold only** if enough positives; **`k_neighbors`** capped.
- **Out-of-fold (OOF) probabilities** stored for all samples → used for ROC, DeLong, calibration-style metrics.

### 8.4 Metrics returned (`evaluate_model`)

| Metric | Description |
|--------|-------------|
| `mean_auc`, `std_auc` | Per-fold ROC AUC mean and SD |
| `ci_lower`, `ci_upper` | **Bootstrap** percentiles (2.5 / 97.5) on OOF predictions (**n_bootstrap** default 100) |
| `brier` | **Brier score** (probability calibration-related) |
| `sensitivity`, `specificity`, `precision`, `f1_score` | At threshold **0.5** on OOF probs |
| `confusion_matrix` | TN, FP, FN, TP |
| `ece` | **Expected calibration error**-style scalar (binned implementation in code—report as computed) |
| `oof_probs` | Saved separately in **`.npz`**, excluded from JSON for size |

### 8.5 DeLong test

- Compares **correlated** ROCs for **`genomic_only`** vs **`full`** on the **same** `y` and OOF probabilities.
- Output: **`delong_pvalue`** in `phase3_ablation.json`.

### 8.6 SHAP

- Optional **`compute_shap`** in `utils/shap_analysis.py`; may require **XGBoost < 3** for full TreeExplainer compatibility (see `requirements.txt` pin).

### 8.7 Saved outputs

| Path | Content |
|------|---------|
| `outputs/results/phase3_ablation.json` | All metrics per variant + DeLong **p** |
| `outputs/results/phase3_oof_probs.npz` | `y`, probs per variant |
| `outputs/results/best_model.pkl` | **XGBoost** trained on **full** feature matrix (all samples) for deployment |
| `outputs/figures/` | SHAP figure if successful |

---

## 9. Phase 4: Figures and Paper Report

**Entry point:** `run_phase4.py`

### 9.1 Figures (typical)

| ID | File | Content |
|----|------|---------|
| Fig 1 | `fig1_architecture.pdf` (+ `.png`) | Schematic: genomic, mechanistic, clinical → fusion → pCR |
| Fig 2 | `fig2_roc_curves.pdf` | ROC for four ablation variants with AUC + CI in legend |
| Fig 4 | `fig4_trajectories.pdf` | Simulated tumour volume trajectories (pCR vs RD cohorts) |
| Fig 5 | `fig5_case_study.pdf` | Example patient: trajectory + illustrative feedback parameters |

**Fig 3:** SHAP beeswarm — only if Phase 3 SHAP step succeeds.

### 9.2 Automated report

- **`scripts/generate_paper_report.py`** → **`outputs/results/PAPER_RESULTS.md`**, **`outputs/results/ablation_table.csv`**
- **`outputs/RESEARCH_OUTPUTS.md`** — quick index for samples, figures, prompts

---

## 10. Phase 5: Streamlit Dashboard

**Entry:** `streamlit run dashboard/app.py` or `run_phase5.py`

### 10.1 Features

- **Tabs:** Cohort overview (pie/bar charts from labels/batch), ablation AUC charts from JSON, prediction view after CSV upload.
- **Upload:** Gene × expression CSV; **fusion** via `TNBCDigitalTwin` + **`best_model.pkl`**.
- **Styling:** Dark theme, Plotly charts, metrics.

### 10.2 Sample file

- **`outputs/samples/sample_gene_expression_test.csv`** — from `scripts/create_sample_gene_csv.py`

---

## 11. Digital Twin Fusion (Runtime Behaviour)

**Module:** `src/fusion/digital_twin.py` — class **`TNBCDigitalTwin`**

### 11.1 Two paths

1. **Full feature vector** (length ≥ **109**): **no** mechanistic re-simulation; **ML probability** = `predict_proba` output; **no** trajectory in return (shortcut path in code).
2. **100-gene vector only** (dashboard default):  
   - Run **`simulate_patient`** → mechanistic features + trajectory.  
   - Build **full** feature row: **[100 genes | 9 mech features | subtype]**.  
   - **`genomic_prob`** = ML `predict_proba` on that row (naming in code: “ML” combines genomic+mech in model).  
   - **`mech_prob`** = `sim["pCR_probability"]`.  
   - **Fused probability:**  
     \[
     p_{\text{fused}} = 0.65 \times p_{\text{ML}} + 0.35 \times p_{\text{mech}}
     \]
   - Returns **trajectory**, **growth rate**, **V_at_cycle2**, and **text recommendation** tier.

### 11.2 Recommendation tiers (`_clinical_recommendation`)

- **> 70%** — “HIGH — Proceed with standard AC-T”  
- **30–70%** — “INTERMEDIATE — …”  
- **< 30%** — “LOW — …”  

*(Illustrative only—not clinical advice.)*

---

## 12. Reported Results (Snapshot)

The following numbers are taken from **`outputs/results/phase3_ablation.json`** and **`outputs/results/PAPER_RESULTS.md`** as integrated in the project. **Use these tables in the manuscript** unless you regenerate the pipeline.

### 12.1 Cohort

| Metric | Value |
|--------|------:|
| Total TNBC samples | **130** |
| pCR | **38** |
| RD | **92** |
| pCR rate | **29.2%** |

**By dataset:**

| Dataset | N | pCR | RD |
|---------|--:|--:|--:|
| GSE20271 | 59 | 13 | 46 |
| GSE20194 | 71 | 25 | 46 |

### 12.2 Ablation — discrimination and calibration-related

| Variant | Mean AUC | 95% CI (bootstrap on OOF) | Brier |
|---------|----------|---------------------------|-------|
| genomic_only | **0.8826** | 0.8132 – 0.9341 | 0.1301 |
| mechanistic_only | **0.6150** | 0.5086 – 0.6934 | 0.3099 |
| genomic_plus_mech | **0.8888** | 0.8173 – 0.9351 | 0.1305 |
| full | **0.8901** | 0.8119 – 0.9376 | 0.1230 |

### 12.3 Ablation — classification at threshold 0.5 (OOF)

| Variant | Sensitivity | Specificity | Precision | F1 |
|---------|-------------|-------------|-----------|-----|
| genomic_only | 0.7632 | 0.8261 | 0.6444 | 0.6988 |
| mechanistic_only | 0.4737 | 0.6522 | 0.3600 | 0.4091 |
| genomic_plus_mech | 0.7895 | 0.8370 | 0.6667 | 0.7229 |
| full | 0.7632 | 0.8478 | 0.6744 | 0.7160 |

### 12.4 Confusion matrices (OOF, threshold 0.5)

**genomic_only:** TN=76, FP=16, FN=9, TP=29  

**full:** TN=78, FP=14, FN=9, TP=29  

### 12.5 ECE (as computed by codebase)

| Variant | ECE |
|---------|-----|
| genomic_only | ~0.603 |
| mechanistic_only | ~0.573 |
| genomic_plus_mech | ~0.590 |
| full | ~0.612 |

*Discuss calibration cautiously; consider reliability diagrams in supplementary material if revising the ECE definition.*

### 12.6 DeLong

- **Full vs genomic-only:** **p ≈ 0.384** → **no significant difference** at conventional α = 0.05 for this sample size and pipeline.

**Interpretation for discussion:** Adding mechanistic + subtype features **does not** significantly beat genomic-only AUC **in this DeLong test**, but **Brier** improves slightly for **full** vs **genomic_only** (e.g., 0.123 vs 0.130); frame as **potential calibration / complementary value** rather than definitive superiority.

---

## 13. Software Stack and Dependencies

**Core:** Python 3; **pandas**, **numpy** (<2 per requirements), **scipy**, **scikit-learn**, **xgboost** (pinned `<3` for SHAP compatibility), **lightgbm**, **imbalanced-learn** (SMOTE), **pyarrow**, **pyyaml**.

**Batch correction:** **pyComBat**.

**Mechanistic:** **scipy.integrate.odeint**; **filterpy** (optional EKF).

**Visualisation:** **matplotlib**, **seaborn**, **plotly**.

**App:** **streamlit**.

**GEO (non-legacy mode):** **GEOparse**, **requests**.

**Interpretability:** **shap**.

See **`requirements.txt`** for exact pins.

---

## 14. Reproducibility: Commands and File Map

### 14.1 Suggested run order

```text
python run_phase1.py    # Data + 100-gene matrix
python run_phase2.py    # Mechanistic features
python run_phase3.py    # ML, ablation, model, SHAP
python run_phase4.py    # Figures + PAPER_RESULTS.md / ablation_table.csv
streamlit run dashboard/app.py
```

Optional:

```text
python scripts/create_sample_gene_csv.py
python scripts/generate_paper_report.py
```

### 14.2 Important paths

| Path | Role |
|------|------|
| `config/config.yaml` | Seeds, GEO IDs, legacy flag, biology gene lists |
| `config/gpl96_probe_gene.csv` | Probe–gene mapping |
| `data/processed/` | All processed tables |
| `data/legacy/` | Legacy GEO CSVs |
| `outputs/results/` | JSON, NPZ, PKL, MD, CSV reports |
| `outputs/figures/` | Paper figures |
| `docs/PROMPT_GEMINI_DEEP_RESEARCH.md` | Literature search prompt |
| `docs/PROMPT_CLAUDE_WRITE_PAPER.md` | Manuscript drafting prompt |

---

## 15. Limitations and Future Work

1. **Sample size (n=130)** — moderate; **wide bootstrap CIs**; risk of **overfitting** despite CV + SMOTE.
2. **Retrospective microarray data** — **platform** and **institution** bias; ComBat reduces but does not remove **biological** batch effects.
3. **Mechanistic model** — **phenomenological** PK/PD and Gompertz parameters; **not** patient-calibrated from drug levels.
4. **Mechanistic-only AUC ~0.62** — supports use as **auxiliary** features, not standalone diagnostic.
5. **DeLong p > 0.05** — **no** proven incremental discrimination vs genomic-only **in this cohort**; value may lie in **interpretability**, **trajectory simulation**, and **transparency**.
6. **EKF** — not fully integrated into training; **Figure 5** is **illustrative**.
7. **Clinical variables** in dashboard (age, size, nodes) — **not** all wired into `best_model.pkl` if only subtype + omics are in training—**clarify in methods** what was actually used in Phase 3 (here: **subtype + expression + mechanistic**).
8. **External validation** — future work: independent cohorts, RNA-seq, prospective collection.

---

## 16. Suggested Paper Structure (Alignment)

1. **Abstract** — TNBC, NAC, pCR; hybrid digital twin; n=130; best AUC ~0.89; ablation; DeLong; limitations.  
2. **Introduction** — Clinical need; ML vs mechanistic; gap; contributions.  
3. **Materials & Methods** — GEO, TNBC definition, preprocessing, feature selection, ODE/PKPD, ML, CV/SMOTE, metrics, DeLong, software.  
4. **Results** — Cohort table; ablation table; ROC narrative; mechanistic AUC; optional trajectory figure.  
5. **Discussion** — Interpretation vs prior signatures; why mechanistic layer helps or not statistically; calibration; ethics; future (SHAP, trials).  
6. **Conclusion** — 2–3 sentences.  
7. **Data/code availability** — GEO accession IDs; GitHub (if public).

---

## Appendix: Key Equations and Parameters

### A.1 Gompertz growth + kill (structure)

\[
\frac{dV}{dt} = r V \ln\frac{K}{V} - \delta(t)\,V, \quad
\delta(t) = \delta_{\max}\,\frac{C(t)}{IC_{50}+C(t)}
\]

### A.2 Digital twin fusion (dashboard path)

\[
p_{\text{fused}} = 0.65\, p_{\text{ML}} + 0.35\, p_{\text{mech}}
\]

### A.3 Subtype encoding

BL1→0, BL2→1, M→2, MSL→3, IM→4, LAR→5 (as in `run_phase3.py` / dashboard `SUBTYPE_MAP`).

---

## Document control

| Field | Value |
|-------|--------|
| **Project name** | TNBC-DT |
| **Primary outcome** | pCR vs RD (binary) |
| **Main model (saved)** | XGBoost on full features |
| **Companion docs** | `TNBC_DT_COMPLETE_GUIDE.md` (long-form guide), `outputs/RESEARCH_OUTPUTS.md` (outputs index) |

**End of TNBC_DT_MANUSCRIPT_CONTEXT.md**
