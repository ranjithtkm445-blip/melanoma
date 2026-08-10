# phase0_baseline.py — Baseline domain characterization for each common disease
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from tqdm import tqdm
from config import HAM_DISEASES, DISEASE_NAMES, FEATURES_DIR, PLOTS_DIR, SAMPLE_PER_DISEASE
from src.data_loader import load_disease_images
from src.feature_extractor import extract_features
from src.visualizer import (plot_feature_histograms, plot_boxplots,
                              plot_pca, plot_tsne)

KEY_FEATURES = [
    "brightness_mean", "brightness_std", "contrast_rms", "contrast_range",
    "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
    "h_mean", "s_mean", "v_mean", "sharpness_var_laplacian",
    "noise_variance", "glcm_contrast", "glcm_homogeneity", "background_pct",
]


def run_phase0(disease: str):
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n{'='*60}")
    print(f"Phase 0 — Baseline: {name}")
    print(f"{'='*60}")

    os.makedirs(os.path.join(FEATURES_DIR, disease), exist_ok=True)
    os.makedirs(os.path.join(PLOTS_DIR, disease), exist_ok=True)

    for domain in ["HAM", "PAD"]:
        print(f"\n  Extracting features — {domain} ({SAMPLE_PER_DISEASE} images)...")
        paths, images = load_disease_images(disease, domain, SAMPLE_PER_DISEASE)
        print(f"  Loaded: {len(images)} images")

        rows = []
        for img in tqdm(images, desc=f"  [{domain}] features", file=__import__('sys').stdout, dynamic_ncols=False, ncols=60):
            try:
                rows.append(extract_features(img))
            except Exception as e:
                print(f"    [WARN] {e}")

        df = pd.DataFrame(rows)
        out_path = os.path.join(FEATURES_DIR, disease, f"{domain}_features.csv")
        df.to_csv(out_path, index=False)
        print(f"  Saved: {out_path}  ({len(df)} rows × {len(df.columns)} features)")

    ham_df = pd.read_csv(os.path.join(FEATURES_DIR, disease, "HAM_features.csv"))
    pad_df = pd.read_csv(os.path.join(FEATURES_DIR, disease, "PAD_features.csv"))

    print(f"\n  Generating plots...")
    plot_feature_histograms(ham_df, pad_df, disease, KEY_FEATURES)
    plot_boxplots(ham_df, pad_df, disease, KEY_FEATURES[:8])
    plot_pca(ham_df, pad_df, disease)
    plot_tsne(ham_df, pad_df, disease)
    print(f"  Plots saved to: {os.path.join(PLOTS_DIR, disease)}")


def main():
    print("Phase 0 — Baseline Domain Characterization")
    print(f"Diseases: {', '.join(DISEASE_NAMES.values())}")
    for disease in HAM_DISEASES:
        run_phase0(disease)
    print("\nPhase 0 complete.")


if __name__ == "__main__":
    main()
