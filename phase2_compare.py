# phase2_compare.py — Disease-wise statistical comparison between HAM and PAD
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from config import HAM_DISEASES, DISEASE_NAMES, FEATURES_DIR, RESULTS_DIR, PLOTS_DIR
from src.statistical_analysis import compare_domains, summarise
from src.visualizer import plot_feature_histograms, plot_boxplots

KEY_FEATURES = [
    "brightness_mean", "contrast_rms", "sharpness_var_laplacian",
    "noise_variance", "r_mean", "g_mean", "b_mean",
    "s_mean", "background_pct", "glcm_contrast",
]


def run_phase2(disease: str):
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n{'='*60}")
    print(f"Phase 2 — Statistical Comparison: {name}")
    print(f"{'='*60}")

    ham_path = os.path.join(FEATURES_DIR, disease, "HAM_all_features.csv")
    pad_path = os.path.join(FEATURES_DIR, disease, "PAD_all_features.csv")

    if not os.path.exists(ham_path) or not os.path.exists(pad_path):
        print(f"  [SKIP] Run phase1_extract.py first for {name}")
        return None

    ham_df = pd.read_csv(ham_path)
    pad_df = pd.read_csv(pad_path)

    comparison = compare_domains(ham_df, pad_df)

    os.makedirs(os.path.join(RESULTS_DIR, disease), exist_ok=True)
    out = os.path.join(RESULTS_DIR, disease, "domain_comparison.csv")
    comparison.to_csv(out, index=False)

    sig = comparison[comparison["Significant"]]
    print(f"\n  Significant differences (p<0.05): {len(sig)} / {len(comparison)} features")
    print(f"\n  Top 10 by effect size (Cohen's d):")
    print(comparison.head(10)[["Feature", "HAM_Mean", "PAD_Mean", "Cohen_d", "T_pvalue"]].to_string(index=False))

    print(f"\n  Generating comparison plots...")
    plot_feature_histograms(ham_df, pad_df, disease, KEY_FEATURES)
    plot_boxplots(ham_df, pad_df, disease, KEY_FEATURES)
    print(f"  Saved: {out}")
    return comparison


def main():
    print("Phase 2 — Disease-wise Statistical Comparison")
    for disease in HAM_DISEASES:
        run_phase2(disease)
    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
