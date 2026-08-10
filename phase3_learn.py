# phase3_learn.py — Learn disease-wise transformation parameters
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from config import HAM_DISEASES, DISEASE_NAMES, FEATURES_DIR, RESULTS_DIR
from src.statistical_analysis import transformation_params


def run_phase3(disease: str):
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n{'='*60}")
    print(f"Phase 3 — Learn Transformation: {name}")
    print(f"{'='*60}")

    ham_path = os.path.join(FEATURES_DIR, disease, "HAM_all_features.csv")
    pad_path = os.path.join(FEATURES_DIR, disease, "PAD_all_features.csv")

    if not os.path.exists(ham_path) or not os.path.exists(pad_path):
        print(f"  [SKIP] Run phase1_extract.py first for {name}")
        return None

    ham_df = pd.read_csv(ham_path)
    pad_df = pd.read_csv(pad_path)

    params = transformation_params(ham_df, pad_df)

    os.makedirs(os.path.join(RESULTS_DIR, disease), exist_ok=True)
    out = os.path.join(RESULTS_DIR, disease, "transform_params.json")
    with open(out, "w") as f:
        json.dump(params, f, indent=2)

    print(f"\n  Transformation parameters learned for {len(params)} features")
    print(f"\n  Key adjustments:")
    key_feats = ["brightness_mean", "contrast_rms", "sharpness_var_laplacian",
                 "noise_variance", "background_pct", "r_mean", "g_mean", "b_mean"]
    for feat in key_feats:
        if feat in params:
            p = params[feat]
            print(f"    {feat:<35} shift={p['shift']:+.2f}  scale={p['scale']:.3f}")

    print(f"\n  Saved: {out}")
    return params


def main():
    print("Phase 3 — Disease-wise Transformation Parameter Learning")
    for disease in HAM_DISEASES:
        run_phase3(disease)
    print("\nPhase 3 complete.")


if __name__ == "__main__":
    main()
