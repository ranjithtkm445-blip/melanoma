# phase4_transform.py — Apply disease-wise transformation to all HAM10000 images
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from config import (HAM_DISEASES, DISEASE_NAMES, RESULTS_DIR,
                    TRANSFORMED_DIR, FEATURES_DIR)
from src.data_loader import load_ham_paths, read_image
from src.transformer import transform_image
from src.feature_extractor import extract_features


def run_phase4(disease: str):
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n{'='*60}")
    print(f"Phase 4 — Image Transformation: {name}")
    print(f"{'='*60}")

    params_path = os.path.join(RESULTS_DIR, disease, "transform_params.json")
    if not os.path.exists(params_path):
        print(f"  [SKIP] Run phase3_learn.py first for {name}")
        return

    with open(params_path) as f:
        params = json.load(f)

    paths = load_ham_paths(disease, n=9999)
    out_dir = os.path.join(TRANSFORMED_DIR, disease)
    os.makedirs(out_dir, exist_ok=True)

    trans_features = []
    print(f"  Transforming {len(paths)} images...")
    for path in tqdm(paths, desc=f"  {name}"):
        try:
            rgb = read_image(path)
            transformed = transform_image(rgb, params)

            fname = os.path.basename(path)
            out_path = os.path.join(out_dir, fname)
            bgr = cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR)
            cv2.imwrite(out_path, bgr)

            trans_features.append(extract_features(transformed))
        except Exception as e:
            print(f"    [WARN] {path}: {e}")

    df = pd.DataFrame(trans_features)
    feat_out = os.path.join(FEATURES_DIR, disease, "TRANSFORMED_features.csv")
    df.to_csv(feat_out, index=False)
    print(f"  Transformed images saved to: {out_dir}")
    print(f"  Transformed features saved to: {feat_out}")


def main():
    print("Phase 4 — Image Transformation")
    for disease in HAM_DISEASES:
        run_phase4(disease)
    print("\nPhase 4 complete.")


if __name__ == "__main__":
    main()
