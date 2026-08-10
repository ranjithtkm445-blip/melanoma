# data_loader.py — Load and sample images from HAM10000 and PAD-UFES-20 by disease
import os
import cv2
import numpy as np
import pandas as pd
from config import (HAM_META, HAM_IMG_DIRS, PAD_META, PAD_IMG_DIRS,
                    DISEASE_MAP, SAMPLE_PER_DISEASE, RANDOM_SEED, TARGET_SIZE)


def _build_lookup(img_dirs: list[str]) -> dict[str, str]:
    lookup = {}
    for d in img_dirs:
        if not os.path.exists(d):
            continue
        for fname in os.listdir(d):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                lookup[fname] = os.path.join(d, fname)
    return lookup


def load_ham_paths(disease: str, n: int = SAMPLE_PER_DISEASE) -> list[str]:
    import json as _json
    _sfile = os.path.join(os.path.dirname(os.path.dirname(__file__)), "settings.json")
    try:
        with open(_sfile) as _f:
            _s = _json.load(_f)
    except Exception:
        _s = {}

    ham_dir  = _s.get("ham_dir") or os.path.dirname(HAM_META)
    ham_mode = _s.get("ham_label_mode", "csv")
    ham_col  = _s.get("ham_label_col", "dx")

    exts = (".jpg", ".jpeg", ".png")

    if ham_mode in ("folder", "root"):
        if ham_mode == "root":
            label_dir = ham_dir
        else:
            label_dir = os.path.join(ham_dir, disease)
        if not os.path.exists(label_dir):
            return []
        paths = [os.path.join(label_dir, f)
                 for f in os.listdir(label_dir) if f.lower().endswith(exts)]
        if len(paths) > n:
            import random as _r; _r.seed(RANDOM_SEED); paths = _r.sample(paths, n)
        return paths

    ham_meta     = _s.get("ham_meta") or HAM_META
    ham_img_dirs = _s.get("ham_img_dirs") or HAM_IMG_DIRS
    df = pd.read_csv(ham_meta)
    subset = df[df[ham_col] == disease].copy()
    if len(subset) > n:
        subset = subset.sample(n=n, random_state=RANDOM_SEED)
    lookup = _build_lookup(ham_img_dirs)
    id_col = "image_id" if "image_id" in df.columns else df.columns[0]
    paths = []
    for img_id in subset[id_col]:
        for ext in [".jpg", ".jpeg", ".png"]:
            fname = img_id + ext
            if fname in lookup:
                paths.append(lookup[fname])
                break
    return paths


def load_pad_paths(disease: str, n: int = SAMPLE_PER_DISEASE) -> list[str]:
    import json as _json
    _sfile = os.path.join(os.path.dirname(os.path.dirname(__file__)), "settings.json")
    try:
        with open(_sfile) as _f:
            _s = _json.load(_f)
    except Exception:
        _s = {}

    pad_dir  = _s.get("pad_dir") or os.path.dirname(PAD_META)
    pad_mode = _s.get("pad_label_mode", "csv")
    pad_col  = _s.get("pad_label_col", "diagnostic")
    disease_map = _s.get("disease_map", {})

    # resolve pad label for this disease
    pad_label = disease_map.get(disease)
    if not pad_label:
        # fall back to old DISEASE_MAP
        pad_label = DISEASE_MAP.get(disease, (disease,))[0]

    exts = (".jpg", ".jpeg", ".png")

    if pad_mode in ("folder", "root"):
        if pad_mode == "root":
            label_dir = pad_dir
        else:
            label_dir = os.path.join(pad_dir, pad_label)
        if not os.path.exists(label_dir):
            return []
        paths = [os.path.join(label_dir, f)
                 for f in os.listdir(label_dir) if f.lower().endswith(exts)]
        if len(paths) > n:
            import random as _r; _r.seed(RANDOM_SEED); paths = _r.sample(paths, n)
        return paths

    # CSV-based loading
    pad_meta = _s.get("pad_meta") or PAD_META
    pad_img_dirs = _s.get("pad_img_dirs") or PAD_IMG_DIRS
    df = pd.read_csv(pad_meta)
    subset = df[df[pad_col] == pad_label].copy()
    if len(subset) > n:
        subset = subset.sample(n=n, random_state=RANDOM_SEED)
    lookup = _build_lookup(pad_img_dirs)
    id_col = "img_id" if "img_id" in df.columns else df.columns[0]
    paths = []
    for img_id in subset[id_col]:
        if img_id in lookup:
            paths.append(lookup[img_id])
    return paths


def read_image(path: str, size: tuple = TARGET_SIZE) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Cannot read: {path}")
    bgr = cv2.resize(bgr, size)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_disease_images(disease: str, domain: str,
                        n: int = SAMPLE_PER_DISEASE) -> tuple[list[str], list[np.ndarray]]:
    from tqdm import tqdm
    paths = load_ham_paths(disease, n) if domain == "HAM" else load_pad_paths(disease, n)
    images = []
    valid_paths = []
    print(f"  [{domain}] Loading {len(paths)} images...", flush=True)
    for p in tqdm(paths, desc=f"  [{domain}] loading", file=__import__('sys').stdout,
                  dynamic_ncols=False, ncols=60):
        try:
            images.append(read_image(p))
            valid_paths.append(p)
        except Exception:
            pass
    print(f"  [{domain}] Loaded {len(images)} images", flush=True)
    return valid_paths, images
