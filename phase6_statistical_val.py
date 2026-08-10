# phase6_statistical_val.py — Compare original HAM → transformed HAM → PAD feature distributions
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from config import HAM_DISEASES, DISEASE_NAMES, FEATURES_DIR, RESULTS_DIR, PLOTS_DIR, PALETTE
from src.statistical_analysis import compare_domains
from src.visualizer import plot_transformation_comparison, plot_pca

KEY_FEATURES = [
    "brightness_mean", "contrast_rms", "sharpness_var_laplacian",
    "noise_variance", "r_mean", "g_mean", "b_mean", "background_pct",
]


def run_phase6(disease: str):
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n{'='*60}")
    print(f"Phase 6 — Statistical Validation: {name}")
    print(f"{'='*60}")

    ham_path  = os.path.join(FEATURES_DIR, disease, "HAM_all_features.csv")
    pad_path  = os.path.join(FEATURES_DIR, disease, "PAD_all_features.csv")
    trans_path= os.path.join(FEATURES_DIR, disease, "TRANSFORMED_features.csv")

    for p, label in [(ham_path, "HAM"), (pad_path, "PAD"), (trans_path, "TRANSFORMED")]:
        if not os.path.exists(p):
            print(f"  [SKIP] Missing {label} features — run earlier phases first")
            return

    ham_df   = pd.read_csv(ham_path)
    pad_df   = pd.read_csv(pad_path)
    trans_df = pd.read_csv(trans_path)

    print(f"\n  Before transformation — HAM vs PAD:")
    before = compare_domains(ham_df, pad_df)
    print(f"  Significant features: {before['Significant'].sum()}")
    print(f"  Mean |Cohen_d|: {before['Cohen_d'].abs().mean():.3f}")

    print(f"\n  After transformation — Transformed HAM vs PAD:")
    after = compare_domains(trans_df, pad_df)
    print(f"  Significant features: {after['Significant'].sum()}")
    print(f"  Mean |Cohen_d|: {after['Cohen_d'].abs().mean():.3f}")

    improvement = before["Cohen_d"].abs().mean() - after["Cohen_d"].abs().mean()
    print(f"\n  Domain gap reduction: {improvement:.3f} (mean |Cohen_d| reduced)")

    merged = before[["Feature", "Cohen_d"]].rename(columns={"Cohen_d": "Cohen_d_before"})
    merged = merged.merge(after[["Feature", "Cohen_d"]].rename(columns={"Cohen_d": "Cohen_d_after"}),
                          on="Feature")
    merged["Improvement"] = merged["Cohen_d_before"].abs() - merged["Cohen_d_after"].abs()

    os.makedirs(os.path.join(RESULTS_DIR, disease), exist_ok=True)
    out = os.path.join(RESULTS_DIR, disease, "statistical_validation.csv")
    merged.to_csv(out, index=False)

    plot_transformation_comparison(ham_df, trans_df, pad_df, disease, KEY_FEATURES)
    print(f"\n  Saved: {out}")
    return merged


def main():
    print("Phase 6 — Statistical Validation")
    for disease in HAM_DISEASES:
        run_phase6(disease)
    print("\nPhase 6 complete.")


if __name__ == "__main__":
    main()
