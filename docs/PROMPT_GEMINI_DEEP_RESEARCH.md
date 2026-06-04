# Prompt for Gemini (Deep Research) — Literature & References

Copy everything below the line into Gemini Deep Research (or similar) to gather **peer-reviewed references** for the TNBC-DT manuscript.

---

## Instructions for the model

You are assisting with a research manuscript on **predicting pathologic complete response (pCR) to neoadjuvant chemotherapy in triple-negative breast cancer (TNBC)** using a **hybrid “digital twin” framework** that combines:

1. **Genomic / transcriptomic machine learning** — a 100-gene signature after batch correction (ComBat) and feature selection, trained with an ensemble (e.g., gradient boosting–style models) with out-of-fold evaluation.
2. **Mechanistic modelling** — Gompertzian tumour growth with chemotherapy kill, linked to a simplified **doxorubicin–cyclophosphamide → paclitaxel (AC–T)** pharmacokinetic/pharmacodynamic scaffold; optional **Extended Kalman Filter (EKF)**-style framing for mid-treatment parameter updates (conceptual feedback loop).
3. **Clinical / subtype context** — TNBC molecular subtyping (e.g., Lehmann et al.–style categories: BL1, BL2, M, MSL, IM, LAR) as categorical inputs.
4. **Data** — retrospective microarray/RNA-seq cohorts from GEO (e.g., studies in the **GSE20194 / GSE20271** family used for neoadjuvant response in breast cancer); outcome: **pCR vs residual disease (RD)** after NAC.

**Your task:** produce a **structured bibliography** of **high-quality, citable sources** (prioritize **peer-reviewed journals**, reviews, and landmark methods papers; include **recent work from roughly 2018–2026** where relevant, plus **classic foundational papers** where necessary).

### For each reference, provide

- Full citation (authors, year, title, journal, volume/pages or DOI).
- **1–3 sentences** on **why it matters** for *our* paper (methods, benchmarking, biological justification, or positioning vs prior ML-only work).
- **Category tag** (choose one or more):  
  `TNBC biology` · `Neoadjuvant / pCR endpoints` · `Genomic predictors / signatures` · `Batch correction / ComBat` · `ML for treatment response` · `Digital twin / ODE–ML coupling` · `PK/PD chemotherapy` · `Breast cancer clinical trials / AC-T` · `Model validation / DeLong / calibration` · `Interpretability / SHAP`

### Explicit search themes (cover all)

1. TNBC definition, epidemiology, and **NAC** standard of care (with emphasis on **taxane–anthracycline** regimens).
2. **Gene expression** and **multigene signatures** for **pCR prediction** in breast cancer or TNBC.
3. **ComBat** and cross-study integration of microarray/RNA-seq.
4. **Ensemble learning**, **class imbalance** (SMOTE, etc.), and **nested** or **out-of-fold** validation in small clinical omics cohorts.
5. **ROC/AUC**, **bootstrap confidence intervals**, **DeLong** tests for comparing correlated ROCs.
6. **Tumour growth models** (Gompertz / logistic) and **ODE**-based chemotherapy effect models.
7. **PK/PD** models for **doxorubicin**, **cyclophosphamide**, **paclitaxel** in breast cancer or oncology (even if not TNBC-specific).
8. **Digital twin** or **hybrid mechanistic–statistical** models in oncology (cite both close analogues and broader control-theory / Kalman filtering in biology if useful).
9. **Lehmann** or **TNBCtype** subtyping and clinical relevance.
10. **Limitations** of purely data-driven vs mechanistic models (to frame the **discussion**.

### Output format

Use **Markdown** with numbered sections by theme. End with a **“Priority reading list”** of **15–25** must-read papers in **descending importance** for writing the Introduction and Discussion.

### Constraints

- Prefer **primary literature** and **authoritative reviews**; flag **preprints** clearly if included.
- Avoid generic web articles; **PubMed-indexed** sources preferred.
- If a claim is controversial (e.g., subtyping stability across platforms), note **conflicting evidence** and cite both sides briefly.

---

*After you receive Gemini’s output, save it as e.g. `docs/GEMINI_REFERENCES.md` and attach it to the Claude prompt alongside `outputs/results/PAPER_RESULTS.md`.*
