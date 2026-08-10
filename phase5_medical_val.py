# phase5_medical_val.py — Verify lesion features are preserved after transformation
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from tqdm import tqdm
from config import (HAM_DISEASES, DISEASE_NAMES, RESULTS_DIR,
                    TRANSFORMED_DIR, FEATURES_DIR)
from src.data_loader import load_ham_paths, read_image
from src.transformer import transform_image
from src.medical_features import extract_medical_features

MEDICAL_FEATURES = [
    "lesion_area_pct", "lesion_perimeter", "lesion_circularity",
    "lesion_eccentricity", "lesion_asymmetry", "border_irregularity",
    "lesion_texture_mean", "lesion_texture_std",
    "lesion_r_mean", "lesion_g_mean", "lesion_b_mean",
]

import json


def run_phase5(disease: str, n: int = 50):
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n{'='*60}")
    print(f"Phase 5 — Medical Validation: {name}")
    print(f"{'='*60}")

    params_path = os.path.join(RESULTS_DIR, disease, "transform_params.json")
    if not os.path.exists(params_path):
        print(f"  [SKIP] Run phase3_learn.py first for {name}")
        return

    with open(params_path) as f:
        params = json.load(f)

    paths = load_ham_paths(disease, n=n)
    before_rows, after_rows = [], []

    print(f"  Comparing {len(paths)} images before and after transformation...")
    for path in tqdm(paths, desc=f"  {name}"):
        try:
            rgb = read_image(path)
            transformed = transform_image(rgb, params)
            before_rows.append(extract_medical_features(rgb))
            after_rows.append(extract_medical_features(transformed))
        except Exception as e:
            print(f"    [WARN] {e}")

    before_df = pd.DataFrame(before_rows)
    after_df  = pd.DataFrame(after_rows)

    print(f"\n  Medical Feature Preservation Report:")
    print(f"  {'Feature':<35} {'Before':>10} {'After':>10} {'Δ%':>8}")
    print(f"  {'-'*65}")

    results = []
    for feat in MEDICAL_FEATURES:
        if feat not in before_df.columns:
            continue
        b_mean = before_df[feat].mean()
        a_mean = after_df[feat].mean()
        delta_pct = abs(a_mean - b_mean) / (abs(b_mean) + 1e-9) * 100
        preserved = "✓" if delta_pct < 5 else "✗"
        print(f"  {preserved} {feat:<33} {b_mean:>10.3f} {a_mean:>10.3f} {delta_pct:>7.2f}%")
        results.append({"Feature": feat, "Before": b_mean, "After": a_mean, "Delta_pct": delta_pct})

    result_df = pd.DataFrame(results)
    os.makedirs(os.path.join(RESULTS_DIR, disease), exist_ok=True)
    out = os.path.join(RESULTS_DIR, disease, "medical_validation.csv")
    result_df.to_csv(out, index=False)
    preserved_count = (result_df["Delta_pct"] < 5).sum()
    print(f"\n  Preserved (Δ < 5%): {preserved_count} / {len(result_df)} features")
    print(f"  Saved: {out}")
    return result_df


def main():
    print("Phase 5 — Medical Validation")
    for disease in HAM_DISEASES:
        run_phase5(disease)
    print("\nPhase 5 complete.")


if __name__ == "__main__":
    main()
