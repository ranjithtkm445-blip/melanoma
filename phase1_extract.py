# phase1_extract.py — Full feature extraction (imaging + medical) for all diseases
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from tqdm import tqdm
from config import HAM_DISEASES, DISEASE_NAMES, FEATURES_DIR
from src.data_loader import load_disease_images
from src.feature_extractor import extract_features
from src.medical_features import extract_medical_features


def extract_all(disease: str, domain: str, n: int = None):
    from config import SAMPLE_PER_DISEASE
    n = n or SAMPLE_PER_DISEASE
    name = DISEASE_NAMES.get(disease, disease)
    print(f"\n  [{domain}] {name} — loading {n} images...")
    paths, images = load_disease_images(disease, domain, n)
    print(f"  Loaded: {len(images)} images")

    rows = []
    for img in tqdm(images, desc=f"  {domain} features"):
        try:
            feat = extract_features(img)
            med  = extract_medical_features(img)
            feat.update(med)
            rows.append(feat)
        except Exception as e:
            print(f"    [WARN] {e}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(FEATURES_DIR, disease), exist_ok=True)
    out = os.path.join(FEATURES_DIR, disease, f"{domain}_all_features.csv")
    df.to_csv(out, index=False)
    print(f"  Saved: {out}  ({len(df)} rows × {len(df.columns)} features)")
    return df


def run_phase1(disease: str):
    print(f"\n{'='*60}")
    print(f"Phase 1 — Feature Extraction: {DISEASE_NAMES.get(disease, disease)}")
    print(f"{'='*60}")
    extract_all(disease, "HAM")
    extract_all(disease, "PAD")
    print(f"Phase 1 complete for {disease}.")


def main():
    print("Phase 1 — Disease-wise Image Feature Extraction")
    for disease in HAM_DISEASES:
        print(f"\n{'='*60}")
        print(f"Disease: {DISEASE_NAMES.get(disease, disease)}")
        print(f"{'='*60}")
        extract_all(disease, "HAM")
        extract_all(disease, "PAD")
    print("\nPhase 1 complete.")


if __name__ == "__main__":
    main()
