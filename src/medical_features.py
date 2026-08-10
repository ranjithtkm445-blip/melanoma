# medical_features.py — Extract lesion-level medical validation features
import cv2
import numpy as np


def extract_medical_features(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = _segment_lesion(gray)
    feats = {}
    feats.update(_lesion_area(mask, gray))
    feats.update(_lesion_shape(mask))
    feats.update(_border_irregularity(mask))
    feats.update(_lesion_texture(gray, mask))
    feats.update(_colour_distribution(rgb, mask))
    return feats


def _segment_lesion(gray: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def _lesion_area(mask: np.ndarray, gray: np.ndarray) -> dict:
    total = mask.size
    lesion_px = int((mask > 0).sum())
    return {
        "lesion_area_px":  lesion_px,
        "lesion_area_pct": float(lesion_px / total * 100),
    }


def _lesion_shape(mask: np.ndarray) -> dict:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"lesion_perimeter": 0.0, "lesion_circularity": 0.0,
                "lesion_eccentricity": 0.0, "lesion_asymmetry": 0.0}
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    circ = float(4 * np.pi * area / (peri ** 2 + 1e-6))

    if len(cnt) >= 5:
        (_, _), (ma, mi), _ = cv2.fitEllipse(cnt)
        ecc = float(np.sqrt(1 - (min(ma, mi) / (max(ma, mi) + 1e-6)) ** 2))
    else:
        ecc = 0.0

    # Asymmetry: compare two halves
    x, y, w, h = cv2.boundingRect(cnt)
    roi = mask[y:y+h, x:x+w]
    half = roi[:, :w//2]
    mirror = np.fliplr(roi[:, w//2:w//2 + half.shape[1]])
    pad = abs(half.shape[1] - mirror.shape[1])
    if pad:
        mirror = np.pad(mirror, ((0,0),(0,pad)))
    asym = float(np.abs(half.astype(int) - mirror.astype(int)).mean())

    return {
        "lesion_perimeter":   float(peri),
        "lesion_circularity": circ,
        "lesion_eccentricity": ecc,
        "lesion_asymmetry":   asym,
    }


def _border_irregularity(mask: np.ndarray) -> dict:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"border_irregularity": 0.0}
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    area = cv2.contourArea(cnt)
    irreg = float(peri / (2 * np.sqrt(np.pi * area + 1e-6)))
    return {"border_irregularity": irreg}


def _lesion_texture(gray: np.ndarray, mask: np.ndarray) -> dict:
    lesion_pixels = gray[mask > 0].astype(float)
    if len(lesion_pixels) == 0:
        return {"lesion_texture_mean": 0.0, "lesion_texture_std": 0.0}
    return {
        "lesion_texture_mean": float(lesion_pixels.mean()),
        "lesion_texture_std":  float(lesion_pixels.std()),
    }


def _colour_distribution(rgb: np.ndarray, mask: np.ndarray) -> dict:
    feats = {}
    for i, ch in enumerate(["r", "g", "b"]):
        pixels = rgb[:, :, i][mask > 0].astype(float)
        if len(pixels) == 0:
            feats[f"lesion_{ch}_mean"] = 0.0
            feats[f"lesion_{ch}_std"]  = 0.0
        else:
            feats[f"lesion_{ch}_mean"] = float(pixels.mean())
            feats[f"lesion_{ch}_std"]  = float(pixels.std())
    return feats
