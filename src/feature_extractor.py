# feature_extractor.py — Extract imaging characteristics from a single RGB image
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from config import GLCM_DISTANCES, GLCM_ANGLES, LBP_RADIUS, LBP_N_POINTS


def extract_features(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv  = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    features = {}
    features.update(_brightness(gray))
    features.update(_contrast(gray))
    features.update(_rgb_stats(rgb))
    features.update(_hsv_stats(hsv))
    features.update(_sharpness(gray))
    features.update(_noise(gray))
    features.update(_glcm(gray))
    features.update(_lbp(gray))
    features.update(_background(gray))
    return features


def _brightness(gray: np.ndarray) -> dict:
    return {
        "brightness_mean": float(gray.mean()),
        "brightness_std":  float(gray.std()),
        "brightness_min":  float(gray.min()),
        "brightness_max":  float(gray.max()),
    }


def _contrast(gray: np.ndarray) -> dict:
    return {
        "contrast_rms": float(gray.std()),
        "contrast_range": float(int(gray.max()) - int(gray.min())),
    }


def _rgb_stats(rgb: np.ndarray) -> dict:
    feats = {}
    for i, ch in enumerate(["r", "g", "b"]):
        c = rgb[:, :, i].astype(float)
        feats[f"{ch}_mean"] = float(c.mean())
        feats[f"{ch}_std"]  = float(c.std())
        feats[f"{ch}_min"]  = float(c.min())
        feats[f"{ch}_max"]  = float(c.max())
    return feats


def _hsv_stats(hsv: np.ndarray) -> dict:
    feats = {}
    for i, ch in enumerate(["h", "s", "v"]):
        c = hsv[:, :, i].astype(float)
        feats[f"{ch}_mean"] = float(c.mean())
        feats[f"{ch}_std"]  = float(c.std())
    return feats


def _sharpness(gray: np.ndarray) -> dict:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return {"sharpness_var_laplacian": float(lap.var())}


def _noise(gray: np.ndarray) -> dict:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = gray.astype(float) - blurred.astype(float)
    return {"noise_variance": float(noise.var())}


def _glcm(gray: np.ndarray) -> dict:
    g = (gray // 8).astype(np.uint8)   # reduce to 32 levels for speed
    mat = graycomatrix(g, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                       levels=32, symmetric=True, normed=True)
    feats = {}
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        feats[f"glcm_{prop}"] = float(graycoprops(mat, prop).mean())
    return feats


def _lbp(gray: np.ndarray) -> dict:
    lbp = local_binary_pattern(gray, LBP_N_POINTS, LBP_RADIUS, method="uniform")
    hist, _ = np.histogram(lbp, bins=LBP_N_POINTS + 2,
                            range=(0, LBP_N_POINTS + 2), density=True)
    feats = {f"lbp_{i}": float(v) for i, v in enumerate(hist)}
    feats["lbp_mean"] = float(lbp.mean())
    feats["lbp_std"]  = float(lbp.std())
    return feats


def _background(gray: np.ndarray) -> dict:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_pct = float((mask == 0).sum() / mask.size * 100)
    return {"background_pct": bg_pct}
