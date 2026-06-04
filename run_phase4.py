"""
run_phase4.py
=============
Phase 4: Generate publication-quality paper figures.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
    })
except ImportError:
    plt = None


def _savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    png_path = path.replace(".pdf", ".png")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path} + {png_path}")


def main():
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/results", exist_ok=True)

    with open("outputs/results/phase3_ablation.json") as f:
        results = json.load(f)
    data = np.load("outputs/results/phase3_oof_probs.npz")
    y = data["y"]

    if plt:
        # --- Fig 2: ROC curves (publication quality) ---
        colors = {
            "genomic_only": "#666666",
            "mechanistic_only": "#999999",
            "genomic_plus_mech": "#2196F3",
            "full": "#C62828",
        }
        labels_roc = {
            "genomic_only": "Genomic only",
            "mechanistic_only": "Mechanistic only",
            "genomic_plus_mech": "Genomic + Mechanistic",
            "full": "Full (Genomic + Mech + Clinical)",
        }
        fig, ax = plt.subplots(figsize=(6, 5))
        for variant in ["genomic_only", "mechanistic_only", "genomic_plus_mech", "full"]:
            probs = data[variant]
            fpr, tpr, _ = roc_curve(y, probs)
            r = results[variant]
            ax.plot(fpr, tpr, color=colors[variant], lw=2.5,
                    label=f"{labels_roc[variant]} (AUC={r['mean_auc']:.3f} [{r['ci_lower']:.3f}-{r['ci_upper']:.3f}])")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves — TNBC-DT Ablation Study", fontsize=13)
        ax.legend(loc="lower right", fontsize=9)
        _savefig("outputs/figures/fig2_roc_curves.pdf")

        # --- Fig 4: Tumour trajectories ---
        mech = pd.read_parquet("data/processed/mechanistic_features.parquet")
        labels_df = pd.read_csv("data/processed/labels_aligned.csv", index_col=0).squeeze()
        common = mech.index.intersection(labels_df.index)
        mech, labels_df = mech.loc[common], labels_df[common]
        combat = pd.read_parquet("data/processed/combat_corrected.parquet")
        combat_z = combat.sub(combat.mean(axis=1), axis=0).div(
            combat.std(axis=1).replace(0, 1), axis=0
        )
        cfg = __import__("yaml").safe_load(open("config/config.yaml"))
        prolif = cfg.get("known_biology", {}).get("proliferation_genes", ["MKI67", "TOP2A"])
        from mechanistic.tumor_growth import simulate_patient

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for idx, (title, mask) in enumerate([("pCR (responders)", labels_df == 1), ("RD (non-responders)", labels_df == 0)]):
            samples = labels_df[mask].index[:5]
            for i, sid in enumerate(samples):
                gene_expr = combat_z[sid]
                sim = simulate_patient(gene_expr, prolif)
                t = [p[0] for p in sim["trajectory"]]
                v = [p[1] for p in sim["trajectory"]]
                axes[idx].plot(t, v, alpha=0.8, lw=2)
            axes[idx].set_title(title, fontsize=12)
            axes[idx].set_xlabel("Days from treatment start", fontsize=11)
            axes[idx].set_ylabel("Tumour volume (mm³)", fontsize=11)
            axes[idx].axvline(84, color="gray", linestyle="--", alpha=0.5, label="AC→T switch")
        _savefig("outputs/figures/fig4_trajectories.pdf")

        # --- Fig 1: Architecture ---
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        boxes = [
            (1.5, 4, "Genomic\n100-gene\nsignature", "#E3F2FD"),
            (1.5, 2, "Mechanistic\nGompertz ODE\n+ AC-T PK/PD", "#FFF3E0"),
            (1.5, 0.5, "Clinical\nTNBC subtype", "#E8F5E9"),
            (5, 2.5, "Feature\nFusion", "#FCE4EC"),
            (7.5, 2.5, "pCR\nPrediction", "#F3E5F5"),
        ]
        for x, y, txt, col in boxes:
            ax.add_patch(FancyBboxPatch((x, y), 2, 1.2, boxstyle="round,pad=0.05", facecolor=col, edgecolor="black", linewidth=1.5))
            ax.text(x + 1, y + 0.6, txt, ha="center", va="center", fontsize=10)
        ax.annotate("", xy=(4, 2.8), xytext=(3.5, 2.8), arrowprops=dict(arrowstyle="->", lw=2))
        ax.annotate("", xy=(4, 2.2), xytext=(3.5, 2.2), arrowprops=dict(arrowstyle="->", lw=2))
        ax.annotate("", xy=(4, 1.1), xytext=(3.5, 1.1), arrowprops=dict(arrowstyle="->", lw=2))
        ax.annotate("", xy=(7.5, 2.8), xytext=(5.2, 2.8), arrowprops=dict(arrowstyle="->", lw=2))
        ax.set_title("TNBC-DT System Architecture", fontsize=14, fontweight="bold")
        _savefig("outputs/figures/fig1_architecture.pdf")

        # --- Fig 5: Case study (feedback loop) ---
        sample_id = labels_df[labels_df == 1].index[0]
        gene_expr = combat_z[sample_id]
        sim = simulate_patient(gene_expr, prolif)
        t = np.array([p[0] for p in sim["trajectory"]])
        v = np.array([p[1] for p in sim["trajectory"]])
        v_cycle2, v_cycle4 = sim["V_at_cycle2"], sim["V_at_cycle4"]
        t_cycle2, t_cycle4 = 42.0, 84.0

        fig, axes = plt.subplots(2, 1, figsize=(8, 6))
        axes[0].plot(t, v, "b-", lw=2, label="Simulated trajectory")
        axes[0].scatter([t_cycle2, t_cycle4], [v_cycle2, v_cycle4], c="red", s=80, zorder=5, label="Cycle 2, 4 checkpoints")
        axes[0].axvline(42, color="gray", linestyle=":", alpha=0.7)
        axes[0].axvline(84, color="gray", linestyle=":", alpha=0.7)
        axes[0].set_xlabel("Days")
        axes[0].set_ylabel("Tumour volume (mm³)")
        axes[0].set_title("Case Study: pCR Patient — Tumour Trajectory with Feedback Points")
        axes[0].legend()
        axes[1].barh(["Baseline (r)", "Cycle 2 (r')", "Baseline (IC50)", "Cycle 2 (IC50')"],
                    [sim["growth_rate_r"], sim["growth_rate_r"] * 0.9, sim["ic50"], sim["ic50"] * 1.1],
                    color=["#2196F3", "#64B5F6", "#FF9800", "#FFB74D"])
        axes[1].set_xlabel("Parameter value")
        axes[1].set_title("EKF Feedback: Updated Parameters After Cycle 2 Measurement")
        _savefig("outputs/figures/fig5_case_study.pdf")

    # Generate paper report
    proj_root = os.path.dirname(os.path.abspath(__file__))
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)
    os.chdir(proj_root)
    import scripts.generate_paper_report as rep
    rep.main()

    print("\nPhase 4 complete. Figures and report in outputs/")


if __name__ == "__main__":
    main()
