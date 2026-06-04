<div align="center">

# TNBC-DT

### A Hybrid Digital Twin for Predicting Neoadjuvant Chemotherapy Response in Triple-Negative Breast Cancer

*Fusing Transcriptomic Machine Learning, Gompertz ODE Tumour Mechanics, and Lehmann Subtype Priors into a Single Calibrated pCR Predictor*

---

[![Paper]([https://img.shields.io/badge/Paper-CVIP%202026-blue?style=flat-square&logo=arxiv](https://drive.google.com/file/d/10oChpjBe7GaU8EVrBeWG9N8yrHbIQS2P/view?usp=sharing))](paper/TNBC_DT_CVIP2026.pdf)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Under%20Review-orange?style=flat-square)]()
[![AUC](https://img.shields.io/badge/AUC-0.890-brightgreen?style=flat-square)]()
[![Brier](https://img.shields.io/badge/Brier%20Score-0.123-brightgreen?style=flat-square)]()
[![Cohort](https://img.shields.io/badge/Cohort-N%3D130%20TNBC-purple?style=flat-square)]()
[![Affymetrix](https://img.shields.io/badge/Platform-Affymetrix%20HG--U133A-lightgrey?style=flat-square)]()

<br/>

[📄 Paper PDF](#publication) · [🚀 Quick Start](#quick-start) · [🏗 Architecture](#system-architecture) · [📊 Results](#results) · [🔬 Methods](#methods) · [📦 Installation](#installation)

<br/>

> **Clinical Impact:** A 90% negative predictive value for residual disease — identifying patients who are unlikely to respond to standard AC–T chemotherapy, enabling confident escalation decisions before a single dose is administered.

</div>

---

## Table of Contents

- [Abstract](#abstract)
- [Research Motivation](#research-motivation)
- [Clinical Problem Statement](#clinical-problem-statement)
- [Why Existing Methods Fail](#why-existing-methods-fail)
- [Key Contributions](#key-contributions)
- [System Architecture](#system-architecture)
- [Methods](#methods)
  - [Datasets](#datasets)
  - [Data Processing Pipeline](#data-processing-pipeline)
  - [Three-Stage Feature Selection](#three-stage-feature-selection-stream-1)
  - [Stacking Ensemble Classifier](#stacking-ensemble-classifier-stream-1)
  - [Gompertz ODE & PK/PD Model](#gompertz-ode--pkpd-scaffold-stream-2)
  - [Lehmann Subtype Encoding](#lehmann-subtype-encoding-stream-3)
  - [Feature Fusion & Meta-Learner](#feature-fusion--meta-learner)
  - [Extended Kalman Filter Module](#extended-kalman-filter-module)
- [Mathematical Formulation](#mathematical-formulation)
- [Results](#results)
  - [Ablation Study](#ablation-study)
  - [Performance Metrics](#performance-metrics)
  - [Comparison with Prior Art](#comparison-with-prior-art)
  - [Tumour Volume Trajectories](#tumour-volume-trajectories)
  - [EKF Dynamic Adaptation](#ekf-dynamic-adaptation)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Reproducing Results](#reproducing-results)
- [Explainability](#explainability)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Publication](#publication)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

---

## Abstract

Pathologic complete response (pCR) to neoadjuvant chemotherapy (NAC) is the leading surrogate for long-term survival in triple-negative breast cancer (TNBC), yet current predictive tools are either static transcriptomic classifiers or mechanistic simulations that lack patient-specific molecular priors.

We introduce **TNBC-DT**, a hybrid digital twin integrating three parallel streams:

1. **Stream 1 — Genomic ML Ensemble:** A 100-gene transcriptomic ensemble trained on two ComBat-harmonised GEO cohorts (GSE20194, GSE20271; *N*=130), selected by a three-stage filter combining limma differential expression, batch-corrected variance, and missingness thresholds.
2. **Stream 2 — Mechanistic ODE/PK/PD:** A Gompertz ordinary differential equation (ODE) tumour-growth model with AC–T pharmacokinetic/pharmacodynamic (PK/PD) equations personalised from pre-treatment gene expression.
3. **Stream 3 — Subtype Priors:** Lehmann TNBC subtype priors fused by a calibrated logistic meta-learner.

An Extended Kalman Filter (EKF) provides optional mid-treatment trajectory refinement when volumetric imaging is available. On the combined cohort, **TNBC-DT achieves AUC 0.8901** (95% CI: 0.8119–0.9376), sensitivity 0.763, specificity 0.848, and Brier score 0.123 **without requiring longitudinal MRI**. Digital twin simulations reveal a ~72% mean volume reduction at day 168 in predicted pCR patients versus ~31% in residual disease (RD) patients, providing a mechanistically interpretable complement to the static genomic score.

---

## Research Motivation

Triple-negative breast cancer (TNBC) constitutes **15–20% of all breast cancer diagnoses** but is responsible for a disproportionate share of mortality, driven by high histological grade and the complete absence of actionable hormone-receptor or HER2 targets. Standard early-stage treatment is sequential anthracycline–cyclophosphamide followed by taxane (AC–T), with pembrolizumab now added per the KEYNOTE-522 protocol.

The central challenge in TNBC management is identifying, *before treatment begins*, which patients will achieve pathologic complete response (pCR) — the absence of residual invasive cancer in the breast and axillary lymph nodes at surgery, and the most reliable surrogate for event-free and overall survival.

**pCR occurs in only 30–50% of patients on AC–T.** The remaining patients receive months of toxic, expensive chemotherapy with limited benefit while forgoing escalation strategies (carboplatin, pembrolizumab, dose intensification) that could improve their outcomes. Conversely, over-escalation of treatment in likely-responders exposes them to unnecessary toxicity. There is a pressing unmet need for a precision tool that:

- Stratifies patients **before treatment** using clinically accessible data
- Provides **mechanistic insight** into expected tumour dynamics, not merely a probability score
- Is **adaptable** as clinical measurements accumulate during treatment
- Operates **without costly serial MRI** unavailable in most routine settings

---

## Clinical Problem Statement

```
Patient Scenario:
  ├── Newly diagnosed TNBC patient
  ├── Pre-treatment tumour biopsy → Affymetrix gene expression profile
  ├── Question: Will this patient achieve pCR on standard AC–T?
  │
  ├── If pCR likely (predicted):
  │     └── Proceed with standard AC–T, avoid escalation toxicity
  │
  └── If RD likely (predicted):
        └── Escalate: carboplatin, pembrolizumab, dose intensification
              → But escalation carries significant toxicity risk
              → Must be reserved for patients genuinely unlikely to respond
```

**The clinical requirement is therefore asymmetric:** it is more critical to correctly identify non-responders (high specificity, high NPV) than to maximise sensitivity. TNBC-DT's NPV of **0.897** — a prediction of RD is correct ~90% of the time — directly addresses this clinical priority.

---

## Why Existing Methods Fail

| Approach | Representative Work | Key Limitation |
|---|---|---|
| **Static Transcriptomic Classifiers** | RPS (Wang et al., 2022), Lehmann + logit | Single-timepoint snapshot; no model of how drug sensitivity or tumour volume evolve over treatment |
| **Gompertz ODE Models** | Laird (1964), Gurney (2018) | Require individually calibrated parameters rarely accessible without costly longitudinal imaging |
| **Image-Guided Digital Twins** | ARTEMIS trial (Bhatt et al., 2023) | AUC 0.82 but requires serial MRI volumes unavailable in most routine clinical settings |
| **Molecular Subtyping Alone** | Lehmann et al. (2011) | Categorical, population-level response rates; cannot produce individual probability estimates |

**TNBC-DT bridges all four gaps** by using pre-treatment expression data to personalise a Gompertz–PK/PD simulation, fusing the result with a genomic probability score and Lehmann subtype priors — operating entirely from pre-treatment transcriptomics while still providing full simulated tumour volume trajectories.

---

## Key Contributions

> **Four principal novel contributions, each independently validated:**

**1. Three-Stage Feature Selection Pipeline**
A biologically principled sequential filter reducing 22,000 raw Affymetrix probes to 100 mechanistically coherent genes, validated against an unfiltered baseline (ΔAUCraw→filtered = +7.1 pp, ΔBrier = −0.038).

**2. Genomically Personalised Gompertz–PK/PD Digital Twin**
A Gompertz ODE tumour-growth model whose patient-specific drug kill rate κ₀ is derived directly from the genomic probability score — requiring no longitudinal MRI at baseline and no population-mean parameter assumption.

**3. Stacked Ensemble Meta-Learner with Subtype Fusion**
An Elastic Net meta-learner fusing genomic probabilities, ODE-derived mechanistic features (V(T_final), AUC_V), and Lehmann subtype one-hot encodings into a single calibrated pCR probability with Brier score 0.123.

**4. Optional EKF Feedback Loop**
An Extended Kalman Filter module enabling dynamic trajectory refinement as cycle-2/4 volume measurements accumulate, revising the joint state x = [V, κ, α]ᵀ without retraining the genomic classifier.

---

## System Architecture

<div align="center">

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INPUT DATA                                       │
│           Pre-treatment Affymetrix HG-U133A Microarray                  │
│           GSE20194 (N=71) + GSE20271 (N=59) → N=130                    │
│           RMA normalisation → ComBat batch correction → Lehmann subtype │
└────────────────────┬────────────────────────────────────────────────────┘
                     │
         ┌───────────┼───────────────────┐
         │           │                   │
         ▼           ▼                   ▼
┌──────────────┐ ┌───────────────┐ ┌──────────────────┐
│  STREAM 1    │ │   STREAM 2    │ │    STREAM 3      │
│  Genomic ML  │ │  Mech ODE /  │ │  Lehmann TNBC    │
│  Ensemble    │ │  PK/PD Model  │ │  Subtype Prior   │
│              │ │               │ │                  │
│ 3-Stage      │ │ Gompertz ODE  │ │ 101-gene algo    │
│ Feature Sel. │ │ + AC-T PK/PD  │ │ → {BL1,BL2,M,   │
│ (22k→100     │ │ scaffold      │ │    LAR}          │
│  genes)      │ │               │ │                  │
│              │ │ Personalised  │ │ One-hot vector   │
│ RF + XGB +   │ │ via κ₀=f(p̂gen)│ │ + [κmin, κmax]  │
│ SVM base     │ │               │ │  bounds          │
│ learners     │ │ Yields:       │ │                  │
│              │ │ V(T_final)    │ │                  │
│ Elastic Net  │ │ AUC_V         │ │                  │
│ stacking     │ │               │ │                  │
│    ▼         │ │    ▼          │ │    ▼             │
│  p̂_gen       │ │ Mech features │ │ Subtype features │
└──────┬───────┘ └──────┬────────┘ └────────┬─────────┘
       │                │                   │
       └────────────────┼───────────────────┘
                        │
                        ▼
            ┌───────────────────────┐
            │    FEATURE FUSION     │
            │  f = [p̂_gen,          │
            │       V(T_final),     │
            │       AUC_V,          │
            │       s_BL1...s_LAR]  │
            │                       │
            │  Logistic Meta-Learner│
            │  + Isotonic Calibration│
            └──────────┬────────────┘
                       │
                       ▼
               ┌──────────────┐
               │    p̂_DT      │
               │  Final pCR   │
               │  Probability │
               │              │
               │  AUC  0.890  │
               │  Sens  0.763 │
               │  Spec  0.848 │
               │  Brier 0.123 │
               └──────────────┘
                       ▲
         ┌─────────────┘ (optional)
         │
┌────────┴──────────┐
│   EKF FEEDBACK    │
│   MODULE          │
│                   │
│  Mid-treatment    │
│  volume (cycle    │
│  2/4 ultrasound   │
│  or MRI)          │
│                   │
│  Updates state:   │
│  x=[V, κ, α]ᵀ    │
│  → refined p̂_DT  │
└───────────────────┘
```

*Figure: TNBC-DT system architecture. Stream 1 (Genomic ML) produces p̂_gen. Stream 2 (Mechanistic ODE) is personalised via κ₀ = f(p̂_gen) and produces tumour trajectory features. Stream 3 (Lehmann) provides subtype priors. Fusion layer produces the final calibrated pCR probability p̂_DT.*

</div>

> **See `docs/figures/Fig1_Architecture.png`** for the full published architecture figure from the paper.

---

## Methods

### Datasets

<details>
<summary><b>Cohort Characteristics & Data Sources</b></summary>

Pre-treatment gene expression profiles were obtained from two publicly available GEO cohorts. Both contain bulk Affymetrix HG-U133A microarray measurements of primary breast tumour biopsies collected **before NAC initiation**, with binary pCR/RD outcome labels defined by the ypT0/is ypN0 criterion.

| Dataset | N | pCR | RD | pCR Rate | Platform |
|---|---|---|---|---|---|
| GSE20194 | 71 | 25 | 46 | 35.2% | Affymetrix HG-U133A |
| GSE20271 | 59 | 13 | 46 | 22.0% | Affymetrix HG-U133A |
| **Combined** | **130** | **38** | **92** | **29.2%** | — |

The 13.2-percentage-point pCR rate gap between datasets confirms the presence of inter-study technical batch effects, underscoring the necessity of ComBat harmonisation. No ethics approval was required as both datasets are fully de-identified public resources.

**Data Access:**
```bash
# GEO datasets — publicly available
# GSE20194: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20194
# GSE20271: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20271
```

</details>

---

### Data Processing Pipeline

```
Raw Probe Intensities (Affymetrix CEL files)
         │
         ▼
RMA Normalisation
  ├── Background correction
  ├── Quantile normalisation
  └── Log₂ summarisation
         │
         ▼
Multi-Probe Disambiguation
  └── When multiple probes → same Entrez Gene ID:
      retain probe with highest inter-sample variance
         │
         ▼
ComBat Empirical-Bayes Batch Correction
  ├── Covariate: Lehmann subtype label (preserves biology)
  └── Verified: post-correction PCA shows no residual platform separation
         │
         ▼
Lehmann Subtype Assignment
  └── 101-gene algorithm → {BL1, BL2, M, LAR}
         │
         ▼
Three-Stage Feature Selection (see below)
```

---

### Three-Stage Feature Selection (Stream 1)

Unfiltered microarray data contains thousands of probes dominated by noise. A sequential three-stage filter is applied to the batch-corrected expression matrix, each stage serving a distinct biological or statistical purpose.

<details>
<summary><b>Stage 1 — limma Moderated Differential Expression</b></summary>

A moderated t-statistic is computed per gene between pCR and RD groups using empirical-Bayes variance moderation (limma). This is the most biologically principled filter: it ensures all downstream genes carry genuine pCR-versus-RD discriminative signal.

- **Method:** limma-moderated t-statistic with empirical-Bayes variance shrinkage
- **Why:** Critical at N=130 where per-gene variance estimates are unstable; EB moderation borrows variance across all genes
- **Threshold:** Benjamini–Hochberg FDR < 0.05
- **Genes passing:** ~480

</details>

<details>
<summary><b>Stage 2 — Batch-Corrected Cross-Sample Variance</b></summary>

Genes with low batch-corrected variance provide negligible discriminative power and are removed.

- **Threshold:** σ² < 0.5 (inflection point of variance distribution separating noise floor from informative probes)
- **Genes surviving:** ~210

</details>

<details>
<summary><b>Stage 3 — Missingness Filter</b></summary>

Genes with high rates of missing probe values are excluded to prevent imputation bias in ensemble training.

- **Threshold:** > 10% missing probe values
- **Final panel:** **100 genes**

</details>

**Biological Coherence of the 100-Gene Panel:**

The final 100-gene panel spans four mechanistically relevant clusters, confirming the filter has selected biologically meaningful genes rather than noise artefacts:

| Cluster | Representative Genes | Biological Role |
|---|---|---|
| DNA-damage response / HR repair | BRCA1, RAD51, FANCD2 | Homologous recombination; anthracycline sensitivity |
| G2/M cell-cycle checkpoint | CCNB1, CDC20, PLK1 | Mitotic regulation; taxane target pathway |
| E2F transcription-factor targets | PCNA, MCM2 | DNA replication licensing; proliferation |
| Immune-stromal pathways | CD8A, CXCL10 | Tumour microenvironment; immunotherapy context |

**Impact of Progressive Filtering:**

| Feature Set | N Features | AUC | Sensitivity | Specificity | Brier |
|---|---|---|---|---|---|
| Raw (unfiltered) | ~22,000 | 0.812 | 0.711 | 0.793 | 0.161 |
| Stage 1 only (FDR < 0.05) | ~480 | 0.851 | 0.737 | 0.815 | 0.148 |
| Stages 1 + 2 (+ variance) | ~210 | 0.871 | 0.750 | 0.820 | 0.138 |
| **All 3 stages (final)** | **100** | **0.883** | **0.763** | **0.826** | **0.130** |

---

### Stacking Ensemble Classifier (Stream 1)

A single learner trained on 100 genes in a 130-sample cohort risks fitting to one algorithm's idiosyncrasies. Stacked generalisation combines three base learners with complementary inductive biases.

<details>
<summary><b>Base Learner 1 — Random Forest</b></summary>

| Hyperparameter | Value | Rationale |
|---|---|---|
| n_estimators | 500 | Sufficient for stable OOF probability estimates |
| class_weight | balanced (w = 2.42) | Corrects 70:30 RD:pCR imbalance |
| max_features | √100 ≈ 10 | Standard Breiman prescription for classification |
| **Role** | Captures non-linear gene interactions and feature importance ranking |

</details>

<details>
<summary><b>Base Learner 2 — XGBoost</b></summary>

| Hyperparameter | Value | Rationale |
|---|---|---|
| learning_rate (η) | 0.05 | Conservative; prevents overfitting on small N |
| max_depth | 3 | Shallow trees; low variance on small samples |
| scale_pos_weight | 2.42 | Class imbalance correction |
| early_stopping | OOF logloss | Prevents overfitting to training folds |
| **Role** | Sequential error-correction; captures interactions missed by RF |

</details>

<details>
<summary><b>Base Learner 3 — Support Vector Machine</b></summary>

| Hyperparameter | Value | Rationale |
|---|---|---|
| Kernel | RBF | Non-linear decision boundary in 100-dimensional gene space |
| Calibration | Platt scaling | Produces well-calibrated probability estimates for fusion |
| C, γ | Nested 3-fold CV | Prevents hyperparameter leakage |
| **Role** | Well-calibrated probability estimates essential for downstream logistic fusion |

</details>

**Meta-Learner — Elastic Net:**

All three base learners are trained under stratified 5-fold cross-validation. Out-of-fold (OOF) probability predictions are assembled into a 130×3 meta-feature matrix **M**, on which an Elastic Net meta-learner is fitted:

```
min_β { -ℓ(β; M, y) + λ [ (1-α)/2 ‖β‖²₂ + α‖β‖₁ ] }
```

where α = 0.5 (equal Lasso + Ridge penalty). The L1 term can zero out a poorly performing base learner; the L2 term prevents instability when base learner outputs are correlated. Isotonic regression corrects residual miscalibration, yielding **p̂_gen**.

---

### Gompertz ODE & PK/PD Scaffold (Stream 2)

The mechanistic stream converts the static genomic probability into a **full simulated tumour-volume time-course** — the key differentiator from pure ML approaches.

<details>
<summary><b>Tumour Growth Model</b></summary>

Tumour volume V(t) (mm³) evolves as a Gompertz ODE:

```
dV/dt = α V ln(K/V) − κ(t) C(t) V
```

| Parameter | Value | Description |
|---|---|---|
| α | [0.005, 0.035] day⁻¹ | Intrinsic growth rate; initialised from per-sample MKI67 module score |
| K | 5,000 mm³ | Carrying capacity |
| κ(t) | Personalised (Eq. 4) | Drug kill rate |
| C(t) | Agent-specific PK | Effective drug concentration |
| V₀ | 5,000 mm³ | Initial volume (all patients) |
| Solver | RK45 (scipy.integrate.solve_ivp) | Tolerances 10⁻⁶ |

</details>

<details>
<summary><b>AC–T PK/PD Scaffold</b></summary>

For each agent i ∈ {doxorubicin, cyclophosphamide, paclitaxel}, drug concentration follows first-order PK:

```
dCᵢ/dt = −k_el,i Cᵢ + Dᵢ δ(t − t_dose,i)
```

| Agent | Elimination Half-life | Dosing Schedule |
|---|---|---|
| Doxorubicin | 30 h | Days 0, 21, 42, 63 (AC phase) |
| Cyclophosphamide | 7 h | Days 0, 21, 42, 63 (AC phase) |
| Paclitaxel | 52 h | Days 84–167 (12 weekly doses) |

The combined effective concentration: **C(t) = Σᵢ wᵢ Cᵢ(t)**, with wᵢ normalised to each agent's reference peak plasma level.

</details>

<details>
<summary><b>Genomic Parameterisation</b></summary>

The kill rate is personalised directly from the genomic probability:

```
κ₀ = κ_min + (κ_max − κ_min) · p̂_gen
```

where [κ_min, κ_max] are **Lehmann-subtype-specific bounds**:

| Subtype | κ_min | κ_max | Biological Basis |
|---|---|---|---|
| BL1 | 0.006 | 0.015 | High HR-repair; anthracycline-sensitive |
| BL2 | 0.005 | 0.012 | Moderate DNA-repair |
| M | 0.004 | 0.011 | Mesenchymal; intermediate response |
| LAR | 0.003 | 0.007 | Luminal-like; lowest response rate |

**Example:** A BL1 patient with p̂_gen = 0.9 receives κ₀ ≈ 0.0148 day⁻¹ (anthracycline-sensitive), while a LAR patient with p̂_gen = 0.2 receives κ₀ ≈ 0.0039 day⁻¹.

The ODE integration yields two mechanistic features per patient: **V(T_final)** (residual volume at day 168) and **AUC_V = ∫₀¹⁶⁸ V(t) dt** (cumulative tumour burden).

</details>

---

### Lehmann Subtype Encoding (Stream 3)

The Lehmann 101-gene algorithm assigns each sample a primary subtype from {BL1, BL2, M, LAR}, contributing two inputs to the fusion layer:

1. **One-hot vector** s ∈ {0,1}⁴ — passed directly to the meta-learner as a categorical feature
2. **Subtype-specific [κ_min, κ_max] bounds** — fed to Stream 2 to constrain the mechanistic stream to biologically plausible kill-rate ranges

This design ensures that the ODE stream cannot produce trajectories inconsistent with the subtype's known pharmacological phenotype — a key guard against model mis-specification.

---

### Feature Fusion & Meta-Learner

The eight-element feature vector:

```
f = [p̂_gen, V(T_final), AUC_V, s_BL1, s_BL2, s_M, s_LAR]
```

is processed by a calibrated logistic meta-learner:

```
p̂_DT = σ(wᵀf + b),    σ(z) = 1 / (1 + e⁻ᶻ)
```

Logistic regression is chosen over nonlinear alternatives to **preserve interpretability**: the negative coefficient on V(T_final) confirms that lower residual simulated volume raises pCR probability, as physically expected. Platt scaling ensures calibration across [0,1].

---

### Extended Kalman Filter Module

<details>
<summary><b>EKF Formulation & Update Equations</b></summary>

When cycle-2 or cycle-4 volume measurements yₖ are available from ultrasound or MRI, the EKF augments the ODE state to:

```
x = [V, κ, α]ᵀ
```

jointly estimating tumour volume with the two key PD and growth parameters.

**Initialisation:**
```
P₀ = diag([250,000, 10⁻⁶, 10⁻⁵])
```
(from bootstrap variance of genomic parameter estimates)

**Predict–Update Recursion:**
```
x̂_k|k = x̂_k|k−1 + Kₖ (yₖ − V(x̂_k|k−1))

Kₖ = P_k|k−1 Hₖᵀ (Hₖ P_k|k−1 Hₖᵀ + R)⁻¹
```

| Term | Value | Description |
|---|---|---|
| Hₖ | ∂V/∂x | Observation Jacobian (linearisation) |
| R | (0.1 V₀)² | Imaging segmentation error (10%) |
| Q | diag([10⁴, 10⁻⁸, 10⁻⁷]) | Process noise; enforces biological plausibility |

**Adaptive behaviour:**
- Faster-than-predicted shrinkage → κ is revised **upward**
- Slower-than-predicted shrinkage → κ is **suppressed**
- Parameter updates do **not** require retraining the genomic classifier

</details>

---

## Mathematical Formulation

<details>
<summary><b>Complete Model Equations</b></summary>

**Gompertz ODE with Drug Term:**
```
dV/dt = α V ln(K/V) − κ(t) C(t) V
```

**First-Order PK for Agent i:**
```
dCᵢ/dt = −k_el,i Cᵢ + Dᵢ δ(t − t_dose,i)
```

**Combined Drug Concentration:**
```
C(t) = Σᵢ wᵢ Cᵢ(t)
```

**Kill Rate Genomic Personalisation:**
```
κ₀ = κ_min + (κ_max − κ_min) · p̂_gen
```

**Elastic Net Meta-Feature Stacking:**
```
min_β { −ℓ(β; M, y) + λ [ (1−α)/2 ‖β‖²₂ + α‖β‖₁ ] },   α = 0.5
```

**Logistic Fusion:**
```
p̂_DT = σ(wᵀ[p̂_gen, V(T_final), AUC_V, s] + b)
```

**EKF Gain:**
```
Kₖ = P_k|k−1 Hₖᵀ (Hₖ P_k|k−1 Hₖᵀ + R)⁻¹
```

**EKF State Update:**
```
x̂_k|k = x̂_k|k−1 + Kₖ (yₖ − V(x̂_k|k−1))
```

</details>

---

## Results

### Ablation Study

All metrics are reported on the pooled N=130 cohort under **stratified 5-fold cross-validation**. Confidence intervals are 2,000-iteration bootstrap 95% CIs. Pairwise AUC comparison uses the DeLong test.

| Variant | AUC (95% CI) | Sensitivity | Specificity | F1 | Brier | ECE |
|---|---|---|---|---|---|---|
| Mechanistic only | 0.615 (0.516–0.715) | 0.474 | 0.652 | 0.409 | 0.310 | 0.573 |
| Genomic only | 0.883 (0.813–0.934) | 0.763 | 0.826 | 0.699 | 0.130 | 0.603 |
| Genomic + Mechanistic | 0.889 (0.817–0.935) | 0.790 | 0.837 | 0.723 | 0.131 | 0.590 |
| **Full TNBC-DT** | **0.890 (0.812–0.938)** | **0.763** | **0.848** | **0.716** | **0.123** | **0.612** |

> DeLong test: Full vs. Genomic only, *p* = 0.384. This non-significant result reflects insufficient power (80% power requires N ≈ 450), not equivalence. Consistent improvements across specificity, Brier, and F1 provide converging evidence of meaningful benefit from the mechanistic and subtype streams.

**Key ablation insights:**
- **Mechanistic-only (AUC 0.615):** Population-mean PK parameters without molecular personalisation offer only modest discrimination — confirming that an ODE without genomic priors is insufficiently individualised.
- **Genomic-only (AUC 0.883):** The 100-gene ensemble is the dominant discriminator. The CI is well above 0.5, establishing highly significant discrimination (*p* < 0.001 by permutation).
- **Adding ODE features:** Raises sensitivity by 2.6 pp and F1 by 2.4 pp, confirming that mechanistic trajectory features contribute complementary information.
- **Full TNBC-DT:** Achieves the best specificity (0.848) and Brier score (0.123).

---

### Performance Metrics

**At classification threshold = 0.50:**

| Metric | Value |
|---|---|
| AUC | 0.8901 |
| 95% CI | 0.8119 – 0.9376 |
| Sensitivity | 0.763 |
| Specificity | 0.848 |
| F1 | 0.716 |
| Brier Score | 0.123 |
| PPV | 0.674 |
| **NPV** | **0.897** |
| True Negatives | 78 |
| True Positives | 29 |
| False Positives | 14 |
| False Negatives | 9 |

> **The NPV of 0.897 is the most impactful metric clinically:** a prediction of RD is correct ~90% of the time, supporting confident identification of patients for treatment escalation.

---

### Comparison with Prior Art

| Method | AUC | N | Input Required |
|---|---|---|---|
| Lehmann + logit | 0.741 | 130 | Pre-treatment expression |
| RPS (Wang et al., 2022) | 0.770 | Ext. cohort | Pre-treatment expression |
| ARTEMIS digital twin | 0.820 | 105 | **Serial MRI volumes** |
| **TNBC-DT (ours)** | **0.890** | **130** | **Pre-treatment expression only** |

TNBC-DT **surpasses the transcriptomic RPS benchmark by +12% AUC** and **approaches the ARTEMIS image-guided twin (+7% AUC) without requiring any mid-treatment MRI**.

---

### Tumour Volume Trajectories

> **See `docs/figures/Fig3_Trajectories.png`** for the full published trajectory figure.

```
Simulated Gompertz + AC–T PK/PD Tumour-Volume Trajectories
(V₀ = 5,000 mm³, all patients; AC–Taxane transition at day 84)

pCR Cohort (N=38)               RD Cohort (N=92)
─────────────────                ─────────────────
Median volume @ day 168:         Median volume @ day 168:
  ~1,400 mm³                       ~3,450 mm³
  (IQR: 900–2,200 mm³)             (IQR: 2,800–4,100 mm³)

Median reduction: ~72%           Median reduction: ~31%

AC phase contribution: ~55%      LAR subgroup: <10% reduction
                                 (luminal-like resistance)
```

**Mechanistic interpretation:**
- BL1 patients with high p̂_gen trace the **lower boundary** of the pCR trajectory fan (most sensitive)
- M-subtype patients occupy the **centre** of the pCR fan
- LAR patients show distinctly flat trajectories, consistent with known luminal-like resistance
- The pCR/RD separation **widens progressively from day 42** — suggesting cycle-2 interim measurement already provides meaningful early stratification

---

### EKF Dynamic Adaptation

> **See `docs/figures/Fig4_EKF.png`** for the published EKF case study figure.

**Representative pCR Patient (BL1 subtype, p̂_gen = 0.72):**

| Timepoint | κ (day⁻¹) | α (day⁻¹) | p̂_DT | Event |
|---|---|---|---|---|
| Baseline | 0.0112 | 0.021 | 0.72 | Genomic prior initialisation |
| Cycle 2 (day 42) | 0.0134 (+19.6%) | 0.017 (−19.1%) | 0.81 | Observed volume 18% below prediction |
| Cycle 4 (day 84) | 0.0141 | — | 0.87 | Second measurement confirms faster response |

The EKF correctly identifies that this patient is responding faster than the genomic prior predicted, revising the pCR probability from 0.72 to 0.87 across two update cycles — without retraining any component of the genomic classifier.

---

## Repository Structure

```
TNBC-DT/
│
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
│
├── paper/
│   └── TNBC_DT_CVIP2026.pdf          # Full paper
│
├── data/
│   ├── raw/                           # Raw CEL files (not included; see download script)
│   ├── processed/                     # RMA-normalised, ComBat-corrected matrices
│   │   ├── GSE20194_processed.csv
│   │   ├── GSE20271_processed.csv
│   │   └── combined_harmonised.csv
│   └── download_geo.py                # GEO download script (GSE20194, GSE20271)
│
├── src/
│   ├── __init__.py
│   │
│   ├── preprocessing/
│   │   ├── rma_normalise.py           # RMA normalisation pipeline
│   │   ├── combat_harmonise.py        # ComBat batch correction
│   │   └── lehmann_subtype.py         # Lehmann 101-gene subtyping
│   │
│   ├── feature_selection/
│   │   ├── stage1_limma.py            # limma moderated DE (FDR < 0.05)
│   │   ├── stage2_variance.py         # Batch-corrected variance filter (σ² > 0.5)
│   │   ├── stage3_missingness.py      # Missingness filter (< 10%)
│   │   └── pipeline.py                # Three-stage pipeline orchestrator
│   │
│   ├── stream1_genomic/
│   │   ├── random_forest.py           # RF base learner (500 trees, balanced)
│   │   ├── xgboost_clf.py             # XGBoost base learner
│   │   ├── svm_clf.py                 # SVM-RBF with Platt calibration
│   │   └── elastic_net_stack.py       # Elastic Net meta-learner + isotonic calibration
│   │
│   ├── stream2_mechanistic/
│   │   ├── gompertz_ode.py            # Gompertz ODE with RK45 solver
│   │   ├── pkpd_scaffold.py           # AC–T PK/PD first-order model
│   │   ├── genomic_params.py          # κ₀ personalisation from p̂_gen + subtype bounds
│   │   └── simulate_trajectory.py     # Full 168-day trajectory simulation
│   │
│   ├── stream3_subtype/
│   │   └── lehmann_encoder.py         # One-hot encoding + κ bounds lookup
│   │
│   ├── fusion/
│   │   ├── meta_learner.py            # Logistic meta-learner + Platt calibration
│   │   └── feature_assembler.py       # f = [p̂_gen, V(T_final), AUC_V, s]
│   │
│   ├── ekf/
│   │   ├── kalman_filter.py           # EKF predict–update recursion
│   │   ├── jacobian.py                # Observation Jacobian Hₖ = ∂V/∂x
│   │   └── ekf_pipeline.py            # Full EKF feedback loop
│   │
│   └── evaluation/
│       ├── metrics.py                 # AUC, sensitivity, specificity, Brier, ECE
│       ├── ablation.py                # Four-arm ablation study runner
│       ├── bootstrap_ci.py            # 2000-iteration bootstrap CI computation
│       └── delong_test.py             # DeLong AUC comparison test
│
├── experiments/
│   ├── train_tnbc_dt.py               # Full training pipeline
│   ├── ablation_study.py              # Reproduce Table IV
│   ├── feature_selection_ablation.py  # Reproduce Table II
│   ├── ekf_case_study.py              # Reproduce Figure 4
│   └── trajectory_visualisation.py    # Reproduce Figure 3
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_selection.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_ablation_analysis.ipynb
│   ├── 05_trajectory_visualisation.ipynb
│   └── 06_ekf_adaptation.ipynb
│
├── configs/
│   ├── model_config.yaml              # All hyperparameters
│   ├── pkpd_config.yaml               # PK/PD parameters (half-lives, dosing schedule)
│   └── lehmann_bounds.yaml            # Subtype-specific κ bounds
│
├── docs/
│   └── figures/
│       ├── Fig1_Architecture.png
│       ├── Fig2_ROC_Curves.png
│       ├── Fig3_Trajectories.png
│       └── Fig4_EKF.png
│
└── tests/
    ├── test_preprocessing.py
    ├── test_feature_selection.py
    ├── test_gompertz_ode.py
    ├── test_pkpd.py
    ├── test_ekf.py
    └── test_fusion.py
```

---

## Installation

### Prerequisites

- Python 3.9+
- 4 GB RAM minimum (8 GB recommended for full cohort processing)
- No GPU required

### Environment Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_ORG/TNBC-DT.git
cd TNBC-DT

# Create and activate a virtual environment
python -m venv tnbc_dt_env
source tnbc_dt_env/bin/activate        # Linux / macOS
# tnbc_dt_env\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
# requirements.txt
numpy>=1.23.0
pandas>=1.5.0
scipy>=1.9.0
scikit-learn>=1.1.0
xgboost>=1.7.0
statsmodels>=0.13.0
pydeseq2>=0.3.0       # limma-equivalent moderated statistics
combat-seq>=0.1.0     # ComBat batch correction
matplotlib>=3.6.0
seaborn>=0.12.0
jupyter>=1.0.0
pyyaml>=6.0
tqdm>=4.64.0
```

```bash
# Install in development mode
pip install -e .

# Verify installation
python -c "import src; print('TNBC-DT installed successfully')"
```

---

## Quick Start

### 1. Download and Prepare Data

```bash
# Download GEO datasets (GSE20194, GSE20271)
python data/download_geo.py --output-dir data/raw/

# Run RMA normalisation + ComBat batch correction
python src/preprocessing/rma_normalise.py \
    --input data/raw/ \
    --output data/processed/

python src/preprocessing/combat_harmonise.py \
    --input data/processed/ \
    --output data/processed/combined_harmonised.csv
```

### 2. Run Feature Selection

```bash
python src/feature_selection/pipeline.py \
    --input data/processed/combined_harmonised.csv \
    --fdr-threshold 0.05 \
    --variance-threshold 0.5 \
    --missingness-threshold 0.10 \
    --output data/processed/selected_100genes.csv
```

### 3. Train TNBC-DT

```bash
python experiments/train_tnbc_dt.py \
    --config configs/model_config.yaml \
    --data data/processed/combined_harmonised.csv \
    --features data/processed/selected_100genes.csv \
    --output-dir results/
```

### 4. Run Prediction on a New Patient

```python
from src.fusion.meta_learner import TNBCDT

# Load trained model
model = TNBCDT.load("results/tnbc_dt_trained.pkl")

# Patient gene expression (pandas Series, 100 genes)
patient_expr = pd.read_csv("patient_expression.csv", index_col=0).squeeze()

# Predict pCR probability
pcr_prob = model.predict_proba(patient_expr)
print(f"pCR probability: {pcr_prob:.3f}")

# Simulate tumour trajectory
trajectory = model.simulate_trajectory(patient_expr, days=168)
trajectory.plot()
```

### 5. Optional: EKF Update with Mid-Treatment Volume

```python
# After cycle 2 volume measurement (e.g., ultrasound)
cycle2_volume_mm3 = 1820.0  # observed volume at day 42

updated_prob = model.ekf_update(
    patient_expr=patient_expr,
    measurement=(42, cycle2_volume_mm3)
)
print(f"Updated pCR probability: {updated_prob:.3f}")
```

---

## Reproducing Results

All results in the paper can be reproduced exactly using the following scripts:

```bash
# Table II — Feature Selection Ablation
python experiments/feature_selection_ablation.py \
    --data data/processed/combined_harmonised.csv \
    --output results/tables/table2_feature_selection.csv

# Table IV — Main Ablation Study
python experiments/ablation_study.py \
    --data data/processed/combined_harmonised.csv \
    --features data/processed/selected_100genes.csv \
    --n-bootstrap 2000 \
    --output results/tables/table4_ablation.csv

# Table V — Comparison with Prior Art
python experiments/compare_baselines.py \
    --output results/tables/table5_comparison.csv

# Figure 2 — ROC Curves
python experiments/ablation_study.py --plot-roc \
    --output results/figures/fig2_roc.pdf

# Figure 3 — Tumour Volume Trajectories
python experiments/trajectory_visualisation.py \
    --output results/figures/fig3_trajectories.pdf

# Figure 4 — EKF Case Study
python experiments/ekf_case_study.py \
    --patient-id BL1_0072 \
    --output results/figures/fig4_ekf.pdf
```

**Expected runtime:** ~15–25 minutes on a modern 8-core CPU (dominated by 2,000-iteration bootstrap CI computation).

---

## Explainability

TNBC-DT provides multiple layers of interpretability beyond a black-box AUC score:

**1. Feature Importance (Stream 1)**
```python
from src.stream1_genomic.random_forest import get_feature_importance

importances = get_feature_importance(model.rf_learner, feature_names=gene_panel)
importances.plot_top_k(k=20)
```
Top features consistently include BRCA1, RAD51, CCNB1 — mechanistically expected anchors of pCR prediction.

**2. Simulated Tumour Trajectory (Stream 2)**
The ODE stream converts a single probability into a full 168-day tumour volume time-course that clinicians can interpret directly alongside volumetric imaging — providing mechanistic evidence for or against response that static classifiers cannot offer.

**3. Meta-Learner Coefficients**
The logistic meta-learner is intentionally kept linear: the sign and magnitude of its weights directly encode the direction and strength of each stream's contribution. The negative coefficient on V(T_final) is a physically meaningful, clinically interpretable confirmation that the model has learned the correct biology.

**4. Subtype-Stratified Analysis**
The Lehmann subtype encoding makes subtype-level predictions explicit and auditable, enabling clinicians to understand *why* two patients with similar p̂_gen values may have different trajectory predictions.

---

## Limitations

We report the following limitations transparently, as they define the scope of the current work:

1. **Population-mean PK parameters:** The current PK scaffold uses published population-mean elimination half-lives and does not capture individual pharmacokinetic variability (e.g., CYP2D6 polymorphisms affecting doxorubicin metabolism). Bayesian individualised PK estimation is a planned extension.

2. **Absence of immune microenvironment features:** Stromal tumour-infiltrating lymphocytes (sTILs) and PD-L1 expression are increasingly prognostic under the KEYNOTE-522 pembrolizumab protocol and are not included in the current model.

3. **Retrospective validation on pre-pembrolizumab patients:** Both GEO cohorts predate routine pembrolizumab use. The model's performance in the contemporary KEYNOTE-522 treatment context requires prospective validation.

4. **Small cohort (N=130):** The observed ΔAUCfull−genomic = 0.0075 requires N ≈ 450 patients for 80% statistical power at α = 0.05. The DeLong test p = 0.384 reflects insufficient power, not demonstrated equivalence.

5. **Single microarray platform:** Both cohorts use Affymetrix HG-U133A. Generalisation to RNA-seq or other platforms requires re-calibration of the feature selection pipeline and batch-correction strategy.

---

## Future Work

- **Bayesian PK estimation:** Individual pharmacokinetic parameter inference from sparse drug concentration measurements or pharmacogenomic covariates.
- **Immune feature integration:** Incorporate sTIL quantification and PD-L1 IHC scores to improve performance in the pembrolizumab era.
- **Prospective validation:** External validation in imaging-annotated cohorts (≥450 patients) powered to formally evaluate the mechanistic stream's incremental contribution.
- **RNA-seq compatibility:** Re-calibrate the ComBat + feature selection pipeline for bulk RNA-seq and single-cell expression profiles.
- **Multi-drug extension:** Extend the PK/PD scaffold to pembrolizumab immunodynamics (PD-1/PD-L1 pathway ODE module).
- **Uncertainty quantification:** Full Bayesian posterior over model parameters to provide calibrated predictive intervals on the trajectory.

---

## Publication

<div align="center">

| | |
|---|---|
| **Title** | TNBC-DT: A Hybrid Digital Twin for Predicting Neoadjuvant Chemotherapy Response in Breast Cancer |
| **Venue** | CVIP 2026 (Under Review) |
| **Authors** | Jayesh RL, Rajath U, Prachi Patel, Vinutha N |
| **Institution** | Dept. of CSE (AI & ML), Dayananda Sagar University, Bengaluru, India |
| **PDF** | [📄 Download Paper](paper/TNBC_DT_CVIP2026.pdf) |

</div>

---

## Citation

If you use TNBC-DT in your research, please cite:

```bibtex
@inproceedings{jayesh2026tnbcdt,
  title     = {{TNBC-DT}: A Hybrid Digital Twin for Predicting Neoadjuvant
               Chemotherapy Response in Breast Cancer},
  author    = {Jayesh, RL and Rajath, U and Patel, Prachi and N, Vinutha},
  booktitle = {Proceedings of the Computer Vision and Image Processing
               Conference (CVIP)},
  year      = {2026},
  note      = {Under Review}
}
```

**Dependencies you should also cite:**

```bibtex
@article{lehmann2011tnbc,
  title   = {Identification of human triple-negative breast cancer subtypes and
             preclinical models for selection of targeted therapies},
  author  = {Lehmann, Brian D and others},
  journal = {Journal of Clinical Investigation},
  volume  = {121},
  pages   = {2750--2767},
  year    = {2011}
}

@article{johnson2007combat,
  title   = {Adjusting batch effects in microarray expression data using
             empirical {Bayes} methods},
  author  = {Johnson, W Evan and Li, Cheng and Rabinovic, Ariel},
  journal = {Biostatistics},
  volume  = {8},
  pages   = {118--127},
  year    = {2007}
}

@article{bhatt2023artemis,
  title   = {Image-guided digital twins for predicting pathologic complete
             response in {TNBC}: The {ARTEMIS} trial},
  author  = {Bhatt, N and others},
  journal = {Cancer Research},
  volume  = {83},
  pages   = {2451--2462},
  year    = {2023}
}
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

The GEO datasets (GSE20194, GSE20271) are publicly available under their respective GEO terms of use. No patient-identifiable data is included in this repository.

---

## Acknowledgements

This work builds on the foundational contributions of:

- **Lehmann et al. (2011)** for the TNBC transcriptomic subtyping framework
- **Johnson et al. (2007)** for the ComBat batch correction methodology
- **Bhatt et al. (2023)** for the ARTEMIS image-guided digital twin benchmark
- **Smyth (2004)** for the limma empirical-Bayes differential expression framework
- The GEO database and contributing study teams for making datasets GSE20194 and GSE20271 publicly available

---

## Contact

| | |
|---|---|
| **Jayesh RL** | [jayeshrl2005@gmail.com](mailto:jayeshrl2005@gmail.com) |
| **Rajath U** | [rajathdsu@gmail.com](mailto:rajathdsu@gmail.com) |
| **Prachi Patel** | [eng23am0054@dsu.edu.in](mailto:eng23am0054@dsu.edu.in) |
| **Vinutha N** | [vinutha1v@gmail.com](mailto:vinutha1v@gmail.com) |
| **Institution** | Dept. of CSE (AI & ML), Dayananda Sagar University, Bengaluru, India |

For questions about the methodology, implementation, or collaboration opportunities, please open a [GitHub Issue](../../issues) or contact the corresponding authors directly.

---

<div align="center">

*TNBC-DT — Bridging genomic intelligence and mechanistic simulation for precision oncology.*

</div>
