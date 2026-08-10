# phase7_converter.py — Disease-wise Dermoscopic-to-Smartphone Image Converter
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
from tqdm import tqdm

from config import (HAM_DISEASES, DISEASE_NAMES, RESULTS_DIR, TRANSFORMED_DIR)
from src.data_loader import load_ham_paths, read_image
from src.transformer import transform_image

COMMON_DISEASES = {
    "mel":   "Melanoma",
    "bcc":   "Basal Cell Carcinoma",
    "nv":    "Nevus",
    "akiec": "Actinic Keratosis",
}


def banner(text: str):
    print(f"\n{'-'*60}")
    print(f"  {text}")
    print(f"{'-'*60}")


def load_params(disease: str) -> dict:
    path = os.path.join(RESULTS_DIR, disease, "transform_params.json")
    if not os.path.exists(path):
        print(f"\n  [ERROR] Transformation parameters not found for {COMMON_DISEASES[disease]}.")
        print(f"  Run phase3_learn.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def main():
    print("\n" + "="*60)
    print("  PHASE 7 — Disease-wise Dermoscopic-to-Smartphone Converter")
    print("="*60)

    # ── Step 1: Select Disease ─────────────────────────────────────
    banner("Step 1 — Common Diseases")
    print()
    keys = list(COMMON_DISEASES.keys())
    for i, k in enumerate(keys, 1):
        print(f"    {i}. {COMMON_DISEASES[k]}")
    print()

    while True:
        try:
            choice = int(input("  Select disease (enter number): ").strip())
            if 1 <= choice <= len(keys):
                break
            print(f"  Enter a number between 1 and {len(keys)}.")
        except ValueError:
            print("  Please enter a valid number.")

    disease = keys[choice - 1]
    disease_name = COMMON_DISEASES[disease]

    banner(f"Selected Disease")
    print(f"\n    {disease_name}\n")

    # ── Step 2: Show available images, ask how many ────────────────
    all_paths = load_ham_paths(disease, n=99999)
    available  = len(all_paths)

    banner("Step 2 — HAM10000 Images Available")
    print(f"\n    {disease_name} Images Available: {available}\n")

    while True:
        try:
            n_convert = int(input(f"  Number of images to convert (1–{available}): ").strip())
            if 1 <= n_convert <= available:
                break
            print(f"  Enter a number between 1 and {available}.")
        except ValueError:
            print("  Please enter a valid number.")

    # ── Step 3: Retrieve images ────────────────────────────────────
    selected_paths = all_paths[:n_convert]

    banner("Step 3 — Retrieved Images")
    print(f"\n    Disease  : {disease_name}")
    print(f"    Retrieved: {n_convert} Dermoscopic Image(s)\n")

    # ── Step 4 & 5: Transform and save ────────────────────────────
    params = load_params(disease)

    out_dir = os.path.join(TRANSFORMED_DIR, "output", disease)
    os.makedirs(out_dir, exist_ok=True)

    banner("Step 4 — Applying Disease-specific Statistical Transformation")
    print(f"\n  Transforming:")
    print(f"    • Brightness   • Contrast   • Colour")
    print(f"    • Sharpness    • Noise      • Background")
    print(f"\n  Preserving:")
    print(f"    • Lesion Shape      • Lesion Size      • Lesion Border")
    print(f"    • Lesion Texture    • Internal Diagnostic Structures\n")

    converted = 0
    for path in tqdm(selected_paths, desc=f"  Converting", unit="img"):
        rgb = read_image(path)
        transformed = transform_image(rgb, params)
        fname = os.path.basename(path)
        # save as PNG to preserve quality
        out_path = os.path.join(out_dir, os.path.splitext(fname)[0] + ".png")
        cv2.imwrite(out_path, cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR))
        converted += 1

    # ── Result ────────────────────────────────────────────────────
    banner("Step 5 — Smartphone-style Images Generated")
    print(f"""
    Input   : {n_convert} Dermoscopic {disease_name} Images
                    |
                    v
    Disease-specific Statistical
    Transformation Engine
                    |
                    v
    Output  : {converted} Smartphone-style {disease_name} Images

    Saved to: {out_dir}
""")


if __name__ == "__main__":
    main()
