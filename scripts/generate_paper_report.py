"""
generate_paper_report.py
========================
Generates comprehensive paper-ready results report after Phase 1-4.
Run: python scripts/generate_paper_report.py

Output: outputs/results/PAPER_RESULTS.md + detailed CSV tables
"""

import os
import sys
import json
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np


def load_results():
    with open("outputs/results/phase3_ablation.json") as f:
        results = json.load(f)
    data = np.load("outputs/results/phase3_oof_probs.npz")
    labels = pd.read_csv("data/processed/labels_aligned.csv", index_col=0).squeeze()
    batch = pd.read_csv("data/processed/batch_aligned.csv", index_col=0).squeeze()
    return results, data, labels, batch


def main():
    os.makedirs("outputs/results", exist_ok=True)

    results, data, labels, batch = load_results()
    y = data["y"]
    n_total = len(y)
    n_pcr = int(y.sum())
    n_rd = n_total - n_pcr
    pcr_rate = 100 * n_pcr / n_total

    # Dataset breakdown
    ds_counts = {}
    for ds in batch.unique():
        mask = batch == ds
        ds_counts[ds] = {
            "n": int(mask.sum()),
            "pCR": int((labels[mask] == 1).sum()),
            "RD": int((labels[mask] == 0).sum()),
        }

    # Build report
    lines = [
        "# TNBC-DT: Paper Results Report",
        f"*Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
        "> **Note:** Re-run `python run_phase3.py` to populate sensitivity, specificity, ECE, and confusion matrices.",
        "",
        "---",
        "",
        "## 1. Dataset Statistics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total TNBC samples | {n_total} |",
        f"| pCR (responders) | {n_pcr} |",
        f"| RD (non-responders) | {n_rd} |",
        f"| pCR rate | {pcr_rate:.1f}% |",
        "",
        "### By dataset",
        "",
        "| Dataset | N | pCR | RD |",
        "|---------|---|-----|-----|",
    ]
    for ds, d in ds_counts.items():
        lines.append(f"| {ds} | {d['n']} | {d['pCR']} | {d['RD']} |")

    def _fmt(v, default="—"):
        if v is None: return default
        try: return f"{float(v):.4f}"
        except (TypeError, ValueError): return str(v)

    lines.extend([
        "",
        "---",
        "",
        "## 2. Ablation Study (Table for Paper)",
        "",
        "| Model variant | AUC | 95% CI | Sensitivity | Specificity | Precision | F1 | Brier | ECE |",
        "|---------------|-----|--------|-------------|-------------|-----------|-----|-------|-----|",
    ])

    for name in ["genomic_only", "mechanistic_only", "genomic_plus_mech", "full"]:
        r = results[name]
        lines.append(
            f"| {name.replace('_', ' ')} | {r['mean_auc']:.4f} | "
            f"[{r['ci_lower']:.4f}–{r['ci_upper']:.4f}] | "
            f"{_fmt(r.get('sensitivity'))} | {_fmt(r.get('specificity'))} | "
            f"{_fmt(r.get('precision'))} | {_fmt(r.get('f1_score'))} | "
            f"{_fmt(r.get('brier'))} | {_fmt(r.get('ece'))} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Statistical Significance",
        "",
        f"- **DeLong test** (full vs genomic-only): p = {results.get('delong_pvalue', 'N/A'):.4f}",
        "",
        "---",
        "",
        "## 4. Confusion Matrices (threshold = 0.5)",
        "",
    ])

    for name in ["genomic_only", "full"]:
        r = results[name]
        cm = r.get("confusion_matrix", {})
        lines.append(f"### {name.replace('_', ' ')}")
        lines.append("")
        lines.append("|  | Predicted RD | Predicted pCR |")
        lines.append("|--|--------------|---------------|")
        lines.append(f"| Actual RD | {cm.get('TN', '—')} | {cm.get('FP', '—')} |")
        lines.append(f"| Actual pCR | {cm.get('FN', '—')} | {cm.get('TP', '—')} |")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 5. Figures Generated",
        "",
        "- `outputs/figures/fig1_architecture.pdf` — System architecture",
        "- `outputs/figures/fig2_roc_curves.pdf` — ROC curves (ablation)",
        "- `outputs/figures/fig3_shap_beeswarm.pdf` — SHAP beeswarm (if xgboost<3)",
        "- `outputs/figures/fig4_trajectories.pdf` — Tumour volume trajectories",
        "- `outputs/figures/fig5_case_study.pdf` — Feedback loop case study",
        "",
        "---",
        "",
        "## 6. Numbers for Abstract/Results",
        "",
        "```",
        f"Total TNBC patients: {n_total}",
        f"pCR rate: {pcr_rate:.1f}%",
        f"Full system AUC: {results['full']['mean_auc']:.4f} (95% CI: {results['full']['ci_lower']:.4f}–{results['full']['ci_upper']:.4f})",
        f"Sensitivity: {_fmt(results['full'].get('sensitivity'))}",
        f"Specificity: {_fmt(results['full'].get('specificity'))}",
        f"Brier score: {_fmt(results['full'].get('brier'))}",
        f"ECE: {_fmt(results['full'].get('ece'))}",
        "```",
    ])

    report_path = "outputs/results/PAPER_RESULTS.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved {report_path}")

    # Save ablation table as CSV
    rows = []
    for name in ["genomic_only", "mechanistic_only", "genomic_plus_mech", "full"]:
        r = results[name]
        row = {
            "variant": name,
            "AUC": r["mean_auc"],
            "AUC_ci_lower": r["ci_lower"],
            "AUC_ci_upper": r["ci_upper"],
            "sensitivity": r.get("sensitivity"),
            "specificity": r.get("specificity"),
            "precision": r.get("precision"),
            "f1_score": r.get("f1_score"),
            "brier": r.get("brier"),
            "ece": r.get("ece"),
        }
        row.update(r.get("confusion_matrix", {}))
        rows.append(row)
    pd.DataFrame(rows).to_csv("outputs/results/ablation_table.csv", index=False)
    print("Saved outputs/results/ablation_table.csv")


if __name__ == "__main__":
    main()
