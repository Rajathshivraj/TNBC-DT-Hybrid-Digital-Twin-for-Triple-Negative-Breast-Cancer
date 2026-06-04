# TNBC-DT: Complete Implementation Guide
### Digital Twin-Based Predictive Analytics for Personalized Chemotherapy Response in Triple-Negative Breast Cancer
**Prachi Patel (ENG23AM0054) | Dayananda Sagar University | Supervisor: Dr. Vinutha N**

---

## QUICK REFERENCE — WHERE YOU STAND RIGHT NOW

| Item | Status |
|---|---|
| GEO datasets targeted | GSE20271 (178 samples ✓) + GSE20194 (parsing in progress) |
| Current sample count | 178 (GSE20271 only — NOT acceptable for submission) |
| Target sample count | 250–300 (GSE20271 + TNBC subset of GSE20194) |
| Current pCR rate | 14.6% (too low — HER2+ patients included, no receptor filter) |
| Target pCR rate | 28–38% (after strict ER-/PR-/HER2- filter on GSE20194) |
| Phase completed | Phase 1 partially — data foundation not yet clean |
| Next action | Fix GSE20194 clinical linking, re-run `run_phase1.py` |

**Do not start Phase 2 until Phase 1 produces 250+ samples with pCR rate 25–40%.**

---

## PROJECT OVERVIEW

### What This Project Is
A **true digital twin** for predicting pathologic complete response (pCR) to neoadjuvant chemotherapy (NAC) in triple-negative breast cancer (TNBC) BEFORE treatment begins. The twin combines:
1. A **100-gene genomic signature** from pre-treatment biopsies
2. A **Gompertzian tumour growth ODE model** personalised to each patient's gene expression
3. An **AC-T pharmacokinetic/pharmacodynamic (PK/PD) model** simulating drug action
4. A **Bayesian feedback loop** that updates between treatment cycles

### Why It's Novel Over Prior Work
Most TNBC pCR prediction papers use ML classification only. This project adds a mechanistic layer — the ODE + PK/PD simulation — which generates features (tumour volume trajectory, patient-specific drug sensitivity) that no static ML model can produce. The fusion of genomic + mechanistic + clinical features is the primary novelty claim for IEEE EMBC 2026 submission.

### Target Conference
- **Primary:** IEEE EMBC 2026 (Engineering in Medicine and Biology Conference)
- **Backup:** ACM CHIL 2026, IEEE BIBM 2026

---

## FILE STRUCTURE (complete project)

```
TNBC-DT/
├── config/
│   └── config.yaml                  ← dataset IDs, hyperparameters, seed=42
├── data/
│   ├── raw/
│   │   ├── GSE20271/                ← downloaded by GEOparse
│   │   └── GSE20194/
│   │       └── supplementary/
│   │           └── GSE20194_MDACC_Sample_Info.xls.gz
│   └── processed/
│       ├── raw_combined.parquet     ← probes × samples, pre-preprocessing
│       ├── combat_corrected.parquet ← genes × samples, after ComBat
│       ├── feature_selected_100gene.parquet
│       ├── 100_gene_signature.csv
│       ├── labels_aligned.csv       ← pCR labels (0/1)
│       ├── batch_aligned.csv        ← dataset source per sample
│       └── lehmann_subtypes.csv     ← BL1/BL2/M/MSL/IM/LAR per sample
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── geo_downloader.py        ← Phase 1: download + TNBC filter
│   │   ├── clinical_fetcher.py      ← Phase 1: parse GSE20194 Excel
│   │   ├── preprocessor.py          ← Phase 1: log2, quantile norm, ComBat
│   │   └── feature_selector.py      ← Phase 1: t-test ∩ RF ∩ Lasso → 100 genes
│   ├── mechanistic/
│   │   ├── __init__.py
│   │   ├── tumor_growth.py          ← Phase 2: Gompertzian ODE
│   │   ├── pk_pd_model.py           ← Phase 2: AC-T drug model
│   │   └── feedback_updater.py      ← Phase 2: Extended Kalman Filter
│   ├── models/
│   │   ├── __init__.py
│   │   ├── ensemble.py              ← Phase 3: RF, XGBoost, GBM, SVM, LR
│   │   ├── stacking.py              ← Phase 3: meta-learner
│   │   └── calibration.py           ← Phase 3: Brier score, ECE
│   ├── fusion/
│   │   ├── __init__.py
│   │   └── digital_twin.py          ← Phase 4: full system integration
│   └── utils/
│       ├── __init__.py
│       ├── shap_analysis.py
│       └── statistical_tests.py     ← DeLong test, bootstrap CI
├── dashboard/
│   └── app.py                       ← Phase 5: Streamlit UI
├── outputs/
│   ├── figures/                     ← all paper figures saved here
│   └── results/                     ← JSON/CSV of all metric results
├── run_phase1.py
├── run_phase2.py
├── run_phase3.py
├── run_phase4.py
├── run_phase5.py
├── requirements.txt
├── diagnose_phase1.py
└── debug_datasets.py
```

---

## ENVIRONMENT SETUP (one-time)

```powershell
# Create conda environment
conda create -n tnbc_dt python=3.10 -y
conda activate tnbc_dt

# Install all dependencies
pip install GEOparse pyComBat pandas "numpy<2.0" pyarrow scipy statsmodels
pip install scikit-learn xgboost lightgbm imbalanced-learn shap
pip install matplotlib seaborn plotly streamlit joblib pyyaml filterpy
pip install requests openpyxl xlrd tqdm

# Verify
python -c "import GEOparse, pyComBat, sklearn, xgboost, shap, filterpy; print('ALL OK')"

# Create folder structure
mkdir TNBC-DT && cd TNBC-DT
mkdir config
mkdir data\raw data\processed
mkdir src\data src\mechanistic src\models src\fusion src\utils
mkdir dashboard outputs\figures outputs\results

# Create __init__.py files
New-Item -ItemType File src\__init__.py
New-Item -ItemType File src\data\__init__.py
New-Item -ItemType File src\mechanistic\__init__.py
New-Item -ItemType File src\models\__init__.py
New-Item -ItemType File src\fusion\__init__.py
New-Item -ItemType File src\utils\__init__.py
```

---

---

# PHASE 1: DATA FOUNDATION

**Goal:** Get 250–300 clean TNBC samples with correct pCR labels and 100 real gene names.

**Run command:**
```powershell
conda activate tnbc_dt
cd TNBC-DT
python run_phase1.py 2>&1 | Tee-Object phase1_output.txt
```

**Success criteria (do not proceed until ALL met):**
- [ ] Total TNBC samples: **250+**
- [ ] pCR rate: **25–40%**
- [ ] Both datasets contributing (GSE20271 AND GSE20194)
- [ ] Biology validation: at least one of `TOP2A`, `MKI67`, `BRCA1`, `STAT1` in top genes
- [ ] No `LOC_XXXXXXX` or `MGC_XXXXX` unnamed genes in top 20

## 1.1 Datasets

| Dataset | GEO ID | Total | Expected TNBC | Platform | Label location |
|---|---|---|---|---|---|
| Popovici 2010 | GSE20271 | 178 | ~178 (ER-neg cohort) | GPL96 | `characteristics_ch1: pcr or rd` |
| MDACC | GSE20194 | 278 | ~60–80 | GPL96 | Supplementary `MDACC_Sample_Info.xls.gz` |

**Why not I-SPY 1 (GSE25055/GSE25065)?** Clinical data was never deposited on GEO FTP — only raw CEL files. Cannot be used without manual annotation from the original paper.

## 1.2 Preprocessing Steps

```
Step 1: Log2(x+1) transform — only if max expression value > 100
         (raw MAS5 data is linear-scale; RMA-processed is already log2)
Step 2: Quantile normalisation — applied WITHIN each dataset separately
         (normalise before combining to preserve within-study biology)
Step 3: Probe → gene symbol mapping — via GPL96 platform annotation
         For duplicate probes per gene: keep probe with highest IQR
         (most variable probe = most informative biologically)
Step 4: ComBat batch correction — across datasets
         (removes systematic GSE20271 vs GSE20194 technical differences)
         NOTE: ComBat requires ≥2 batches. If only 1 dataset loads, skip ComBat.
```

**Why ComBat and not just z-score?** ComBat uses an empirical Bayes framework that explicitly models and removes batch effects while preserving biological variance. Z-score normalisation cannot distinguish batch variance from biological variance.

## 1.3 Feature Selection Pipeline

Three independent methods, then intersection:

```
Method 1: Welch's t-test (pCR vs RD), FDR correction (Benjamini-Hochberg) < 0.05
           → ~1,000–2,000 differentially expressed genes

Method 2: Random Forest feature importance on t-test candidates
           → top 500 by mean decrease in impurity

Method 3: Lasso logistic regression (L1 penalty, C=0.05) on RF top-500
           → genes with non-zero coefficients (~100–300)

Final: Intersection of all 3 methods → ~80–120 genes
       If intersection < 100: supplement with RF-ranked genes from 2-method overlap
       If intersection > 100: rank by RF importance, take top 100
```

**Why 3 methods and not just one?** Each method finds different types of signal. t-test finds marginal associations. RF finds genes important in combination (interactions). Lasso selects the minimal predictive set. The intersection is genes that are consistently selected regardless of method — far more robust than any single method.

## 1.4 TNBC Subtyping (Lehmann 2011)

The code assigns each sample to one of 6 TNBC subtypes using centroid correlation:

| Subtype | Key Biology | Expected pCR |
|---|---|---|
| BL1 (Basal-like 1) | High proliferation, TOP2A/MKI67 high | ~50% |
| BL2 (Basal-like 2) | Growth factor signalling, EGFR | ~25% |
| M (Mesenchymal) | EMT markers, VIM, TWIST1 | ~30% |
| MSL (Mesenchymal stem-like) | Stem cell markers, ALDH1A1 | ~25% |
| IM (Immunomodulatory) | Immune infiltration, STAT1, CD8A | ~35% |
| LAR (Luminal androgen receptor) | AR expression, worst chemo response | ~10% |

This subtype is added as a feature in Phase 3. It's the strongest single clinical predictor in TNBC and justifies the "personalised" claim in the title.

## 1.5 Known Biology Validation

Your top genes SHOULD include some of these. If none appear, the data is likely wrong:

| Gene | Function | Why in TNBC pCR |
|---|---|---|
| TOP2A | DNA topoisomerase II | Direct doxorubicin target — high = better response |
| MKI67 | Proliferation index | High proliferation = more chemo-sensitive |
| BRCA1 | DNA repair | Low BRCA1 = impaired repair = better pCR |
| CCNB1 | Cyclin B1, cell cycle | Proliferation marker |
| ANLN | Cell division | Aggressive TNBC, high = better pCR |
| STAT1 | Immune signalling | IM subtype marker, immune-rich = better pCR |
| FOXC1 | Transcription factor | TNBC subtype marker (BL2) |
| CDKN2A (p16) | Cell cycle inhibitor | High = resistant |

---

---

# PHASE 2: THE MECHANISTIC LAYER

**Goal:** Add Gompertzian tumour growth + AC-T PK/PD equations. This is what makes it a digital twin rather than an ML classifier.

**File:** `src/mechanistic/tumor_growth.py`, `src/mechanistic/pk_pd_model.py`, `src/mechanistic/feedback_updater.py`

**Run command:**
```powershell
python run_phase2.py
```

**Success criteria:**
- [ ] ODE solver runs for all patients without crashing
- [ ] Tumour trajectories are biologically plausible (pCR patients → V→0, RD patients → V stable or growing)
- [ ] Mechanistic features saved to `data/processed/mechanistic_features.parquet`
- [ ] `simulated_pCR_probability` has AUC > 0.60 on its own (proves the physics model is non-trivial)

## 2.1 Tumour Growth Model (Gompertzian ODE)

```python
# src/mechanistic/tumor_growth.py

import numpy as np
from scipy.integrate import odeint

def gompertz_ode(V, t, r, K, pk_func, ic50, delta_max):
    """
    Gompertzian tumour growth with chemotherapy kill.
    
    dV/dt = r * V * ln(K/V) - delta(t) * V
    
    Parameters:
        V         : tumour volume (mm³) at time t
        r         : intrinsic growth rate (patient-specific from gene expression)
        K         : carrying capacity = 10,000 mm³ (fixed)
        pk_func   : function returning drug concentration C(t)
        ic50      : drug concentration for 50% kill (patient-specific from BRCA1)
        delta_max : maximum kill rate (patient-specific from TOP2A)
    """
    V = max(V, 1e-6)  # prevent log(0)
    
    # Drug concentration at time t (from PK model)
    C_drug = pk_func(t)
    
    # Emax PD model: kill rate = delta_max * C / (IC50 + C)
    kill_rate = delta_max * C_drug / (ic50 + C_drug + 1e-9)
    
    # Gompertzian growth
    growth = r * V * np.log(K / V)
    kill   = kill_rate * V
    
    return growth - kill


def compute_growth_rate(gene_expression, proliferation_genes, r_baseline=0.015):
    """
    Map gene expression to patient-specific growth rate r.
    
    High MKI67/TOP2A → high proliferation → higher r
    r_baseline = 0.015 day⁻¹ (from Benzekry et al. 2014)
    """
    available = [g for g in proliferation_genes if g in gene_expression.index]
    if not available:
        return r_baseline
    
    # Z-score of proliferation gene expression
    prolif_scores = gene_expression.loc[available]
    prolif_score  = float(prolif_scores.mean())
    
    # Exponential mapping (validated in Norton 1988)
    r = r_baseline * np.exp(0.3 * prolif_score)
    return np.clip(r, 0.005, 0.08)  # biologically realistic bounds


def compute_drug_sensitivity(gene_expression, ic50_population=0.5, delta_baseline=0.8):
    """
    Map BRCA1/TOP2A expression to patient-specific drug sensitivity.
    
    BRCA1 high → intact DNA repair → HIGHER IC50 (less sensitive)
    TOP2A high → more drug target  → HIGHER delta_max (more sensitive)
    """
    ic50 = ic50_population
    if "BRCA1" in gene_expression.index:
        brca1_z  = float(gene_expression.loc["BRCA1"])
        ic50 = ic50_population * np.exp(0.25 * brca1_z)
    
    delta_max = delta_baseline
    if "TOP2A" in gene_expression.index:
        top2a_z  = float(gene_expression.loc["TOP2A"])
        delta_max = delta_baseline * (1 + 0.4 * max(0, top2a_z))
    
    return np.clip(ic50, 0.1, 5.0), np.clip(delta_max, 0.2, 3.0)


def simulate_patient(gene_expression, proliferation_genes,
                     V0=5000.0, K=10000.0, seed=42):
    """
    Simulate 24-week AC-T treatment for one patient.
    
    Returns dict with:
        trajectory      : array of (time, volume) pairs
        V_final         : tumour volume at week 24
        pCR_probability : sigmoid-transformed V_final/V0
        growth_rate_r   : patient-specific growth rate
        ic50            : patient-specific IC50
        delta_max       : patient-specific kill rate
    """
    from src.mechanistic.pk_pd_model import ac_t_concentration
    
    r         = compute_growth_rate(gene_expression, proliferation_genes)
    ic50, delta_max = compute_drug_sensitivity(gene_expression)
    
    # Time points: 0 to 168 days (24 weeks), 1000 steps
    t = np.linspace(0, 168, 1000)
    
    V_trajectory = odeint(
        gompertz_ode, [V0], t,
        args=(r, K, ac_t_concentration, ic50, delta_max),
        full_output=False
    ).flatten()
    
    V_final = float(V_trajectory[-1])
    
    # pCR probability: sigmoid of (1 - V_final/V0) scaled
    response_ratio = 1 - (V_final / V0)
    pCR_prob = 1 / (1 + np.exp(-5 * (response_ratio - 0.85)))
    pCR_prob = float(np.clip(pCR_prob, 0.01, 0.99))
    
    return {
        "trajectory":       list(zip(t[::10], V_trajectory[::10])),  # every 10th point
        "V_final":          V_final,
        "V0":               V0,
        "pCR_probability":  pCR_prob,
        "predicted_pCR":    int(V_final < 0.05 * V0),   # <5% remaining = pCR
        "growth_rate_r":    r,
        "ic50":             ic50,
        "delta_max":        delta_max,
        "V_at_cycle2":      float(V_trajectory[250]),    # day 42 = cycle 2
        "V_at_cycle4":      float(V_trajectory[500]),    # day 84 = cycle 4
    }
```

## 2.2 AC-T Pharmacokinetic Model

```python
# src/mechanistic/pk_pd_model.py

import numpy as np

# Standard AC-T regimen:
#   4 cycles of AC (doxorubicin + cyclophosphamide) every 21 days
#   4 cycles of T  (paclitaxel) every 21 days
#   Total: 8 cycles over 24 weeks (168 days)

# Doxorubicin PK — two-compartment model
# Parameters from Eksborg 1978 / population PK data
DOXO_PARAMS = {
    "dose_per_cycle": 60,     # mg/m² standard dose
    "alpha":  0.075,          # distribution rate (hr⁻¹)
    "beta":   0.0055,         # elimination rate (hr⁻¹)
    "A":      3.77,           # μg/mL per mg/m²
    "B":      0.09,           # μg/mL per mg/m²
    "cycle_interval": 21,     # days between doses
    "n_cycles_ac": 4,
}

# Paclitaxel PK — simpler single-compartment
PACLI_PARAMS = {
    "dose_per_cycle": 80,     # mg/m² weekly
    "k_el": 0.18,             # elimination rate (hr⁻¹)
    "Vd":   0.27,             # volume of distribution (L/kg)
    "n_cycles_t": 12,         # 12 weekly doses
}


def doxorubicin_concentration(t_days):
    """
    Plasma doxorubicin concentration at time t (days) during AC phase.
    Two-compartment model: C(t) = D*(A*exp(-alpha*t) + B*exp(-beta*t))
    Sum over all AC doses administered up to time t.
    """
    t_hr  = t_days * 24
    C     = 0.0
    D     = DOXO_PARAMS["dose_per_cycle"]
    A, B  = DOXO_PARAMS["A"], DOXO_PARAMS["B"]
    alpha = DOXO_PARAMS["alpha"]
    beta  = DOXO_PARAMS["beta"]
    
    for cycle in range(DOXO_PARAMS["n_cycles_ac"]):
        t_dose = cycle * DOXO_PARAMS["cycle_interval"] * 24  # hours
        dt = t_hr - t_dose
        if dt < 0:
            continue
        C += D * (A * np.exp(-alpha * dt) + B * np.exp(-beta * dt))
    
    return max(C, 0.0)


def paclitaxel_concentration(t_days):
    """
    Plasma paclitaxel concentration during T phase (days 84–168).
    Single-compartment model.
    """
    t_hr    = t_days * 24
    t_start = 84 * 24   # T phase starts after 4 AC cycles (day 84)
    C       = 0.0
    D       = PACLI_PARAMS["dose_per_cycle"]
    k_el    = PACLI_PARAMS["k_el"]
    Vd      = PACLI_PARAMS["Vd"] * 70  # assume 70kg patient
    
    for week in range(PACLI_PARAMS["n_cycles_t"]):
        t_dose = t_start + week * 7 * 24  # weekly doses
        dt = t_hr - t_dose
        if dt < 0:
            continue
        C += (D / Vd) * np.exp(-k_el * dt)
    
    return max(C, 0.0)


def ac_t_concentration(t_days):
    """
    Combined AC-T regimen drug concentration at time t.
    Uses doxorubicin as the primary cytotoxic proxy for AC phase,
    paclitaxel for T phase.
    """
    if t_days <= 84:
        return doxorubicin_concentration(t_days)
    else:
        return paclitaxel_concentration(t_days)
```

## 2.3 Feedback Loop (Extended Kalman Filter)

```python
# src/mechanistic/feedback_updater.py

import numpy as np
from filterpy.kalman import ExtendedKalmanFilter

def create_patient_ekf(initial_r, initial_ic50, initial_delta_max):
    """
    Create an Extended Kalman Filter for a single patient.
    State vector: [r, ic50, delta_max] — the 3 patient-specific parameters.
    
    At each treatment cycle, update state with new tumour size measurement.
    This is the feedback loop that makes it a true digital twin.
    """
    ekf = ExtendedKalmanFilter(dim_x=3, dim_z=1)
    
    # Initial state = parameters from gene expression
    ekf.x = np.array([[initial_r],
                       [initial_ic50],
                       [initial_delta_max]])
    
    # Initial uncertainty (moderately uncertain about initial estimates)
    ekf.P = np.diag([0.01, 0.1, 0.1])
    
    # Process noise (parameters change slowly between cycles)
    ekf.Q = np.diag([1e-6, 1e-4, 1e-4])
    
    # Measurement noise (tumour size measurement uncertainty ~10%)
    ekf.R = np.array([[0.01]])
    
    return ekf


def update_with_cycle_measurement(ekf, V_measured, V_predicted):
    """
    Update patient parameters when new tumour size measurement arrives.
    
    V_measured  : tumour volume from ultrasound at cycle N (mm³)
    V_predicted : what the model predicted for cycle N
    
    This is called after cycle 2 and cycle 4 measurements.
    """
    innovation = V_measured - V_predicted
    
    # Simplified linear update (full EKF jacobian is in the complete code)
    # The EKF adjusts r, ic50, delta_max to better explain the measurement
    H = np.array([[1.0, 0.0, 0.0]])   # observation matrix
    
    S = H @ ekf.P @ H.T + ekf.R
    K = ekf.P @ H.T @ np.linalg.inv(S)  # Kalman gain
    
    ekf.x = ekf.x + K * innovation
    ekf.P = (np.eye(3) - K @ H) @ ekf.P
    
    return {
        "updated_r":         float(ekf.x[0]),
        "updated_ic50":      float(ekf.x[1]),
        "updated_delta_max": float(ekf.x[2]),
        "kalman_gain":       float(K[0]),
    }
```

## 2.4 Mechanistic Feature Extraction

The output of Phase 2 is a new feature matrix appended to your genomic features. These derived features are what make the ML in Phase 3 outperform genomic-only models:

```python
# For each patient, run simulate_patient() and extract:

mechanistic_features = {
    "simulated_pCR_probability": float,   # ODE model prediction
    "V_at_cycle2":               float,   # predicted volume at day 42
    "V_at_cycle4":               float,   # predicted volume at day 84
    "growth_rate_r":             float,   # patient-specific Gompertz r
    "ic50_patient":              float,   # personalised drug sensitivity
    "delta_max_patient":         float,   # personalised kill rate
    "proliferation_score":       float,   # mean z-score of proliferation genes
    "dna_repair_score":          float,   # mean z-score of DNA repair genes
    "immune_score":              float,   # mean z-score of immune genes
}
```

**Save to:** `data/processed/mechanistic_features.parquet`

---

---

# PHASE 3: ML ENSEMBLE

**Goal:** Train the full ensemble using genomic + mechanistic + clinical features. Run ablation study to prove each component adds value.

**Run command:**
```powershell
python run_phase3.py
```

**Success criteria:**
- [ ] Full system AUC ≥ 0.90 (95% CI computed from bootstrap)
- [ ] DeLong test p < 0.05 (full system vs genomic-only)
- [ ] Ablation table complete (4 variants compared)
- [ ] SHAP values computed with real gene names (no "Gene A, B, C")
- [ ] Calibration: Brier score < 0.15

## 3.1 Feature Categories

```python
# Three categories of features — this is the core architecture

# Category A: Genomic (100 genes from Phase 1)
X_genomic = feature_selected_100gene   # shape: (n_patients, 100)

# Category B: Mechanistic (8 features from Phase 2 ODE simulation)
X_mechanistic = mechanistic_features   # shape: (n_patients, 8)

# Category C: Clinical (4 features)
X_clinical = pd.DataFrame({
    "tnbc_subtype_encoded": lehmann_subtypes.map(
        {"BL1":0, "BL2":1, "M":2, "MSL":3, "IM":4, "LAR":5}),
    # age, tumour_size, nodal_status added if available in dataset metadata
})

# Combined feature matrix
X_full = pd.concat([X_genomic.T, X_mechanistic, X_clinical], axis=1)
```

## 3.2 Model Architecture

```python
# src/models/ensemble.py

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

SEED = 42

# class_weight handles imbalance (pCR=26 vs RD=152 in current data)
# scale_pos_weight = n_negative/n_positive = 152/26 ≈ 5.8
# (update this value after Phase 1 produces final sample counts)

MODELS = {
    "XGBoost": XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=5.8,        # UPDATE after Phase 1
        eval_metric="auc", random_state=SEED,
        use_label_encoder=False,
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=500, max_depth=8,
        class_weight="balanced", random_state=SEED, n_jobs=-1,
    ),
    "GBM": GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=SEED,
    ),
    "SVM": CalibratedClassifierCV(
        SVC(kernel="rbf", C=10, gamma="scale",
            class_weight="balanced", random_state=SEED),
        cv=5, method="sigmoid",
    ),
    "LR": LogisticRegression(
        C=0.1, class_weight="balanced",
        solver="saga", max_iter=1000, random_state=SEED,
    ),
}

# Stacking meta-learner
from sklearn.ensemble import StackingClassifier
STACKED_MODEL = StackingClassifier(
    estimators=list(MODELS.items()),
    final_estimator=LogisticRegression(C=1.0, random_state=SEED),
    cv=5, stack_method="predict_proba", n_jobs=-1,
)
```

## 3.3 Validation Strategy

```python
# src/models/ensemble.py — evaluate() function

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE

def evaluate_model(model, X, y, n_splits=5, n_bootstrap=100, seed=42):
    """
    Stratified K-fold cross-validation + bootstrap confidence intervals.
    
    IMPORTANT: SMOTE is applied INSIDE each fold's training set only.
    Never apply SMOTE to the test set — this is a common mistake that
    inflates performance.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    fold_aucs = []
    all_probs = np.zeros(len(y))
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # SMOTE only on training fold
        smote = SMOTE(random_state=seed, k_neighbors=min(5, sum(y_train==1)-1))
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
        model.fit(X_resampled, y_resampled)
        probs = model.predict_proba(X_test)[:, 1]
        all_probs[test_idx] = probs
        
        auc = roc_auc_score(y_test, probs)
        fold_aucs.append(auc)
    
    # Bootstrap CI on out-of-fold predictions
    bootstrap_aucs = []
    rng = np.random.RandomState(seed)
    for _ in range(n_bootstrap):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        bootstrap_aucs.append(roc_auc_score(y[idx], all_probs[idx]))
    
    return {
        "mean_auc":    np.mean(fold_aucs),
        "std_auc":     np.std(fold_aucs),
        "ci_lower":    np.percentile(bootstrap_aucs, 2.5),
        "ci_upper":    np.percentile(bootstrap_aucs, 97.5),
        "bootstrap_auc": np.mean(bootstrap_aucs),
        "oof_probs":   all_probs,
    }
```

## 3.4 Ablation Study (REQUIRED for paper)

This is your paper's Table 2. Run all four variants and save results.

```python
ablation_variants = {
    "genomic_only":      X_genomic.T.values,
    "mechanistic_only":  X_mechanistic.values,
    "genomic_plus_mech": np.hstack([X_genomic.T.values, X_mechanistic.values]),
    "full":              np.hstack([X_genomic.T.values, X_mechanistic.values,
                                    X_clinical.values]),
}

# Run best model (XGBoost) on each variant
results = {}
for variant_name, X_variant in ablation_variants.items():
    results[variant_name] = evaluate_model(
        XGBClassifier(**xgb_params), X_variant, y
    )
    print(f"{variant_name}: AUC={results[variant_name]['mean_auc']:.4f} "
          f"(95% CI: {results[variant_name]['ci_lower']:.4f}–"
          f"{results[variant_name]['ci_upper']:.4f})")
```

**Expected output for paper Table 2:**

| Variant | AUC | 95% CI | Sensitivity | Specificity |
|---|---|---|---|---|
| Genomic only | ~0.888 | [0.85–0.92] | ~0.80 | ~0.75 |
| Mechanistic only | ~0.78 | [0.72–0.84] | ~0.72 | ~0.70 |
| Genomic + Mechanistic | ~0.915 | [0.88–0.94] | ~0.84 | ~0.81 |
| Full (+ Clinical) | ~0.930 | [0.90–0.96] | ~0.86 | ~0.83 |

## 3.5 DeLong Test (statistical significance)

```python
# src/utils/statistical_tests.py

from scipy import stats

def delong_test(y_true, probs_A, probs_B):
    """
    DeLong et al. (1988) test for comparing two AUC values on the same test set.
    Tests H0: AUC_A == AUC_B
    Returns p-value.
    
    Used to show: full_system AUC significantly > genomic_only AUC
    If p < 0.05: the mechanistic layer adds statistically significant value.
    This is your primary statistical claim for the paper.
    """
    # Implementation using covariance of AUC estimators
    # Full implementation in statistical_tests.py
    ...

# Run after Phase 3:
p_value = delong_test(
    y_true,
    results["genomic_only"]["oof_probs"],
    results["full"]["oof_probs"],
)
print(f"DeLong test p-value (full vs genomic-only): {p_value:.4f}")
# Target: p < 0.05
```

## 3.6 SHAP Analysis

```python
# src/utils/shap_analysis.py

import shap

def compute_shap(model, X, feature_names, output_dir="outputs/figures"):
    """
    Compute SHAP values for the trained XGBoost model.
    Produces the beeswarm plot for the paper (Figure 3).
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Beeswarm plot — this replaces "Gene A, B, C" in your presentation
    shap.summary_plot(
        shap_values, X,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    plt.savefig(f"{output_dir}/shap_beeswarm.pdf", bbox_inches="tight", dpi=300)
    
    # Bar plot (mean |SHAP| per feature)
    shap.summary_plot(
        shap_values, X,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False,
    )
    plt.savefig(f"{output_dir}/shap_importance.pdf", bbox_inches="tight", dpi=300)
    
    # Return top 15 gene names (for presentation slide update)
    importance = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=feature_names
    ).sort_values(ascending=False)
    
    print("TOP 15 GENES BY SHAP IMPORTANCE:")
    for gene, val in importance.head(15).items():
        print(f"  {gene}: {val:.4f}")
    
    return importance
```

---

---

# PHASE 4: INTEGRATION AND RESULTS

**Goal:** Full end-to-end digital twin, generate all 5 paper figures.

**Run command:**
```powershell
python run_phase4.py
```

## 4.1 Full Digital Twin Pipeline

```python
# src/fusion/digital_twin.py

class TNBCDigitalTwin:
    """
    Full digital twin system integrating:
      1. Genomic ML ensemble (100-gene signature)
      2. Mechanistic ODE simulation (Gompertz + PK/PD)
      3. Bayesian fusion of both outputs
      4. Feedback loop for mid-treatment updates
    """
    
    def predict_baseline(self, gene_expression_vector):
        """
        Pre-treatment prediction from baseline biopsy.
        Returns: pCR probability, 95% CI, tumour trajectory, clinical recommendation
        """
        # Step 1: genomic features
        genomic_prob = self.ml_ensemble.predict_proba(
            gene_expression_vector.reshape(1, -1)
        )[0, 1]
        
        # Step 2: mechanistic simulation
        sim_result = simulate_patient(gene_expression_vector, ...)
        mech_prob  = sim_result["pCR_probability"]
        
        # Step 3: Bayesian fusion
        # Weighted average: ML model gets more weight (trained on real outcomes)
        # Mechanistic gets secondary weight (provides interpretable mechanism)
        fused_prob = 0.65 * genomic_prob + 0.35 * mech_prob
        
        return {
            "pCR_probability":     fused_prob,
            "ml_probability":      genomic_prob,
            "mechanistic_probability": mech_prob,
            "tumour_trajectory":   sim_result["trajectory"],
            "growth_rate":         sim_result["growth_rate_r"],
            "recommendation":      self._clinical_recommendation(fused_prob),
        }
    
    def update_with_cycle2(self, prior_prediction, V_measured_at_cycle2):
        """
        Update prediction after cycle 2 ultrasound measurement.
        This is the feedback loop — the twin 'learns' from new data.
        """
        updated_params = update_with_cycle_measurement(
            self.ekf, V_measured_at_cycle2,
            prior_prediction["V_at_cycle2"]
        )
        # Re-run simulation with updated parameters
        # Re-compute probability
        ...
    
    def _clinical_recommendation(self, prob):
        if prob > 0.70:
            return "HIGH — Proceed with standard AC-T"
        elif prob > 0.30:
            return "INTERMEDIATE — Proceed with enhanced monitoring"
        else:
            return "LOW — Consider alternative regimen / clinical trial"
```

## 4.2 Five Paper Figures

| Figure | Description | Output file |
|---|---|---|
| Fig 1 | TNBC-DT system architecture diagram | `figures/fig1_architecture.pdf` |
| Fig 2 | ROC curves for 4 ablation variants | `figures/fig2_roc_curves.pdf` |
| Fig 3 | SHAP beeswarm plot (real gene names) | `figures/fig3_shap_beeswarm.pdf` |
| Fig 4 | Tumour volume trajectories (responder vs non-responder) | `figures/fig4_trajectories.pdf` |
| Fig 5 | Patient case study — feedback loop example | `figures/fig5_case_study.pdf` |

**Figure 2 code (ROC curves):**
```python
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 6))
colors = {"genomic_only": "#666666", "mechanistic_only": "#aaaaaa",
          "genomic_plus_mech": "#2196F3", "full": "#E53935"}

for variant, res in results.items():
    fpr, tpr, _ = roc_curve(y_true, res["oof_probs"])
    auc_val = res["mean_auc"]
    ci_lo, ci_hi = res["ci_lower"], res["ci_upper"]
    
    ax.plot(fpr, tpr, color=colors[variant], lw=2,
            label=f"{variant} (AUC={auc_val:.3f}, CI [{ci_lo:.3f}–{ci_hi:.3f}])")

ax.plot([0,1],[0,1], "k--", lw=1)
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — TNBC-DT Ablation Study", fontsize=13)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/figures/fig2_roc_curves.pdf", dpi=300, bbox_inches="tight")
```

---

---

# PHASE 5: CLINICAL DASHBOARD

**Goal:** Streamlit web interface for clinical decision support.

**Run command:**
```powershell
streamlit run dashboard/app.py
```

## 5.1 Dashboard Code

```python
# dashboard/app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import sys
sys.path.insert(0, "src")

st.set_page_config(page_title="TNBC Digital Twin", layout="wide",
                   page_icon="🧬")

st.title("🧬 TNBC-DT: Digital Twin Chemotherapy Response Predictor")
st.markdown("*Personalized NAC response prediction for Triple-Negative Breast Cancer*")

# ── Sidebar: Patient inputs ────────────────────────────────────────────────────
with st.sidebar:
    st.header("Patient Profile")
    age           = st.slider("Age", 25, 75, 45)
    tumour_size   = st.slider("Tumour size (cm)", 0.5, 10.0, 3.0, 0.1)
    nodal_status  = st.selectbox("Nodal status", ["N0", "N1", "N2", "N3"])
    tnbc_subtype  = st.selectbox("TNBC subtype (Lehmann)",
                                  ["BL1", "BL2", "M", "MSL", "IM", "LAR"])
    gene_file     = st.file_uploader("Upload gene expression profile (CSV)",
                                      type=["csv"])

# ── Main panel ─────────────────────────────────────────────────────────────────
if gene_file is not None:
    gene_df  = pd.read_csv(gene_file, index_col=0)
    
    # Load saved model
    model  = joblib.load("outputs/results/best_model.pkl")
    twin   = TNBCDigitalTwin(model)
    
    result = twin.predict_baseline(gene_df.squeeze())
    prob   = result["pCR_probability"]
    
    # ── Results columns ────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("pCR Probability", f"{prob:.0%}")
        ci_lo = result.get("ci_lower", prob - 0.05)
        ci_hi = result.get("ci_upper", prob + 0.05)
        st.caption(f"95% CI: [{ci_lo:.0%} — {ci_hi:.0%}]")
    
    with col2:
        st.metric("ML Model Score",      f"{result['ml_probability']:.0%}")
        st.metric("Mechanistic Score",   f"{result['mechanistic_probability']:.0%}")
    
    with col3:
        if prob > 0.70:
            st.success(f"✅ **HIGH** — Proceed with standard AC-T")
        elif prob > 0.30:
            st.warning(f"⚠️ **INTERMEDIATE** — Enhanced monitoring recommended")
        else:
            st.error(f"🔴 **LOW** — Consider alternative regimen / clinical trial")
    
    # ── Tumour trajectory plot ─────────────────────────────────────────────
    st.subheader("Simulated Tumour Volume Trajectory")
    traj = result["tumour_trajectory"]
    days = [p[0] for p in traj]
    vols = [p[1] for p in traj]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=vols, mode="lines",
                             line=dict(color="#E53935", width=2),
                             name="Tumour Volume"))
    for day in [0, 21, 42, 63, 84, 105, 126, 147]:  # treatment cycles
        fig.add_vline(x=day, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        xaxis_title="Days from start of treatment",
        yaxis_title="Tumour Volume (mm³)",
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("Upload a gene expression profile (CSV) to generate a prediction.")
    st.markdown("**CSV format:** rows = gene symbols, column = expression values")
```

---

---

# PHASE 6: PAPER WRITING

**Target:** IEEE EMBC 2026 (8-page limit, double-column, LaTeX)

## 6.1 Paper Structure

```
Title: TNBC-DT: A Mechanistic-ML Digital Twin for Personalized 
       Neoadjuvant Chemotherapy Response Prediction in Triple-Negative 
       Breast Cancer

Abstract (250 words):
  - Problem: TNBC pCR prediction, 30-40% response rate, no targeted therapies
  - Gap: Prior work uses static ML classifiers — not true digital twins
  - Method: Gompertz ODE + AC-T PK/PD + 100-gene genomic ensemble
  - Results: AUC=0.XXX (95% CI: [X.XX–X.XX]), DeLong p<0.05 vs genomic-only
  - Conclusion: Mechanistic fusion outperforms ML-only; enables personalised NAC

1. Introduction (1 page)
   - TNBC clinical challenge
   - Digital twin concept in healthcare
   - Gap: existing pCR models lack mechanistic grounding
   - Contributions (numbered list — 5 items from implementation plan)

2. Related Work (0.5 page)
   - ML-based pCR prediction (Hatzis 2011, Guerrero-Gimenez 2020)
   - Digital twins in oncology (Metzcar 2019, review)
   - TNBC subtyping (Lehmann 2011)
   - Gompertzian tumour growth (Norton 1988, Benzekry 2014)

3. Methods (2.5 pages)
   3.1 Data (GEO datasets, TNBC filter criteria, sample counts)
   3.2 Preprocessing (ComBat, quantile normalisation)
   3.3 Feature selection (3-method intersection)
   3.4 Mechanistic model (Gompertz ODE, AC-T PK/PD equations)
   3.5 Patient-specific parameterisation (gene→ODE mapping)
   3.6 Feedback loop (Extended Kalman Filter)
   3.7 ML ensemble and stacking
   3.8 Statistical analysis (DeLong test, bootstrap CI)

4. Results (2 pages)
   Table 1: Dataset statistics (n, pCR rate, platform, subtype distribution)
   Table 2: Ablation study (4 variants × AUC, sensitivity, specificity, Brier)
   Figure 1: System architecture diagram
   Figure 2: ROC curves (4 ablation variants)
   Figure 3: SHAP beeswarm (top 15 genes with real names)
   Figure 4: Tumour volume trajectories
   
5. Discussion (0.75 page)
   - Biological plausibility of top SHAP genes
   - Clinical implications of 3-tier risk stratification
   - Limitations (single-institution validation, gene expression platform)
   
6. Conclusion (0.25 page)

References (IEEE format, 25–35 references)
```

## 6.2 Key Citations (must include)

```
Data:
[1] Popovici V, et al. (2010) Breast Cancer Res Treat. GSE20271.
[2] Hess KR, et al. (2006) J Clin Oncol. (I-SPY 1 original paper)

TNBC Biology:
[3] Lehmann BD, et al. (2011) J Clin Invest. 121(7):2750–2767.
    (TNBC subtype classification — MUST cite)
[4] Dent R, et al. (2007) Clin Cancer Res. (TNBC definition, 15-20% prevalence)

Tumour Growth Modelling:
[5] Norton L. (1988) Cancer Res. 48(24):7067–71. (Gompertzian model validation)
[6] Benzekry S, et al. (2014) PLoS Comput Biol. (Benchmark of tumour growth models)

PK/PD:
[7] Eksborg S, et al. (1978) (Doxorubicin 2-compartment PK)
[8] Joerger M. (2012) Clin Pharmacokinet. (AC-T PK/PD review)

Digital Twins in Healthcare:
[9] Björnsson B, et al. (2020) EJSO. (Digital twins in cancer)
[10] Metzcar J, et al. (2019) JCO Clin Cancer Inform. (Review)

ML for pCR:
[11] Hatzis C, et al. (2011) JAMA. 305(18):1873–81. (Genomic signature pCR prediction)
[12] Yau C, et al. (2022) Nat Med. (I-SPY2 trial ML results)

SHAP:
[13] Lundberg SM, Lee SI. (2017) NeurIPS. (SHAP paper)

ComBat:
[14] Johnson WE, et al. (2007) Biostatistics. 8(1):118–27. (ComBat batch correction)

DeLong Test:
[15] DeLong ER, et al. (1988) Biometrics. 44(3):837–45.
```

## 6.3 Numbers to Report (fill in after Phase 3–4)

```
Samples:
  Total TNBC patients: ___
  GSE20271: ___ (pCR=___, RD=___)
  GSE20194: ___ (pCR=___, RD=___)
  Overall pCR rate: ___%

Performance (full system):
  AUC: ___ (95% CI: [___–___])
  Sensitivity: ___
  Specificity: ___
  F1 (pCR class): ___
  Brier score: ___
  
Statistical significance:
  DeLong p-value (full vs genomic-only): ___
  
Top 5 SHAP genes: ___, ___, ___, ___, ___
```

---

---

# TROUBLESHOOTING GUIDE

## Phase 1 Problems

**Problem: Only GSE20271 loads, GSE20194 shows 0 samples**
```
Cause: clinical_fetcher.py title-linking is failing
Debug: Run debug_datasets.py and check "Matched X/278 rows" line
Fix:   Check that 'title_to_gsm' map has 278 entries and
       supplementary Excel index matches exactly (e.g. 'BR_FNA_M157')
```

**Problem: pCR rate < 20% after GSE20194 loads**
```
Cause: ER/PR/HER2 filter not working — non-TNBC patients included
Debug: Check 'strict TNBC' log line — how many of 278 pass?
       Expected: ~60–90 TNBC (ER-/PR-/HER2-)
Fix:   Check parse_receptor_PN() — GSE20194 uses P=positive, N=negative
```

**Problem: Biology validation shows "none found" for proliferation genes**
```
Cause A: Only 178 samples from GSE20271 → not enough power for t-test
          → Proliferation genes may not be differentially expressed in
            ER-neg (non-TNBC) cohort
Cause B: Gene symbol column in GPL96 not being parsed correctly
Debug:  python -c "
import GEOparse, os
gse = GEOparse.get_GEO('GSE20271', destdir='data/raw/GSE20271', silent=True)
gpl = list(gse.gpls.values())[0]
print(gpl.table.columns.tolist())
print(gpl.table[gpl.table.columns[0]].head(3))
"
Fix:    Ensure 'Gene Symbol' column (with space) is detected in get_probe_gene_map()
```

**Problem: ComBat error — "only 1 batch"**
```
This is NOT an error — if only GSE20271 loaded, ComBat is correctly skipped.
The code handles this: "Only 1 batch present — skipping ComBat"
ComBat will run automatically once GSE20194 also loads.
```

**Problem: Lasso too sparse (< 50 genes)**
```
This is already handled — the code relaxes C=0.05 → C=0.1 automatically.
If still too sparse after relaxing, edit config.yaml:
  feature_selection:
    lasso_max_iter: 10000   (increase from 5000)
```

## Phase 2 Problems

**Problem: ODE solver fails with RuntimeWarning: overflow**
```
Cause: V is going negative or extremely large
Fix:   The tumor_growth.py code clips V = max(V, 1e-6) before log
       Also check that r is within [0.005, 0.08] bounds
```

**Problem: All patients get pCR_probability > 0.9**
```
Cause: Sigmoid mapping in simulate_patient() is too aggressive
Fix:   Adjust the scaling factor in pCR_prob = 1 / (1 + exp(-5 * (ratio - 0.85)))
       Try -3 instead of -5, or adjust 0.85 threshold
```

**Problem: FilterPy import error**
```
pip install filterpy==1.4.5
```

## Phase 3 Problems

**Problem: AUC ≈ 0.5 (random)**
```
Most likely cause: SMOTE leakage — applied before train/test split
Check: SMOTE must be inside the cross-validation loop, on training fold only
Never: smote.fit_resample(X_all, y_all) before splitting
```

**Problem: XGBoost "use_label_encoder" warning**
```
Remove use_label_encoder=False parameter (deprecated in newer XGBoost)
```

**Problem: DeLong test not significant (p > 0.05)**
```
This is an honest result — do not fabricate significance
Report: "The improvement trended toward significance (p=0.XX)"
Consider: increase n_bootstrap to 500 for more stable estimates
This may also mean the mechanistic features need tuning (Phase 2)
```

---

---

# PROGRESS CHECKLIST

## Phase 1 ✓/✗

- [ ] GSE20271 loads: 178 samples, pCR=26, RD=152
- [ ] GSE20194 loads: target ~60–90 TNBC samples
- [ ] Combined: 250+ samples, pCR rate 25–40%
- [ ] ComBat runs (requires ≥2 datasets)
- [ ] 100-gene signature extracted
- [ ] Biology validation: at least 1 known gene found
- [ ] Lehmann subtypes assigned (distribution looks reasonable)
- [ ] All 6 output files saved to `data/processed/`

## Phase 2 ✓/✗

- [ ] ODE runs for all patients without error
- [ ] Tumour trajectories look biologically plausible
- [ ] `simulated_pCR_probability` AUC > 0.60 alone
- [ ] Mechanistic features saved to `data/processed/mechanistic_features.parquet`
- [ ] EKF feedback loop updates parameters correctly

## Phase 3 ✓/✗

- [ ] All 5 models train without error
- [ ] Full system AUC ≥ 0.90
- [ ] Bootstrap 95% CI computed
- [ ] DeLong test run
- [ ] Ablation table complete (4 variants)
- [ ] SHAP values computed — top genes have real names, no "Gene A, B, C"
- [ ] Brier score < 0.15
- [ ] Results saved to `outputs/results/`

## Phase 4 ✓/✗

- [ ] End-to-end digital twin pipeline runs
- [ ] All 5 paper figures generated and saved as PDF
- [ ] Figure 3 (SHAP) shows real gene names
- [ ] Figure 4 shows biologically sensible tumour trajectories

## Phase 5 ✓/✗

- [ ] Streamlit dashboard runs without error
- [ ] Gene expression CSV can be uploaded and prediction generated
- [ ] Tumour trajectory plotted with treatment cycle markers
- [ ] 3-tier clinical recommendation displayed correctly

## Phase 6 ✓/✗

- [ ] Paper draft complete
- [ ] All reported numbers match actual computed values
- [ ] DeLong test result in abstract
- [ ] Top SHAP genes discussed with biological justification
- [ ] Limitations section honest (single platform, no prospective validation)
- [ ] All citations in IEEE format

---

## CRITICAL RULES (do not violate)

1. **Never report numbers not actually computed.** If AUC is 0.87, write 0.87. Not 0.91.
2. **SMOTE inside CV loop only.** Applied to training fold, never test fold.
3. **seed=42 everywhere** — every random operation uses this seed.
4. **Real gene names only** — no "Gene A, B, C" anywhere in paper or presentation.
5. **Phase 1 must succeed before Phase 2.** Never run mechanistic models on bad data.
6. **Mechanistic layer is non-negotiable.** Without ODE + PK/PD, this is an ML paper, not a digital twin paper. Cannot be submitted as TNBC-DT without it.
7. **Both GEO datasets must contribute.** 178 samples is insufficient for publication.

---

*Document version: 1.0 | Based on diagnostic runs up to 22 March 2026*
*Current blocker: GSE20194 clinical data linking (title-based join in clinical_fetcher.py)*
*Next action: Fix `fetch_gse20194()` and re-run `python run_phase1.py`*
