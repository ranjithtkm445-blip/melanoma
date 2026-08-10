# transformer.py — Apply disease-wise statistical transformation between domains
import cv2
import numpy as np


def transform_image(rgb: np.ndarray, params: dict, reverse: bool = False) -> np.ndarray:
    """Transform image using learned statistical parameters.
    reverse=False : Dermoscopic -> Smartphone
    reverse=True  : Smartphone  -> Dermoscopic
    """
    result = rgb.astype(np.float32)

    # Per-channel mean shift
    for i, ch in enumerate(["r", "g", "b"]):
        mean_key = f"{ch}_mean"
        if mean_key in params:
            if reverse:
                shift = params[mean_key]["ham_mean"] - params[mean_key]["pad_mean"]
            else:
                shift = params[mean_key]["pad_mean"] - params[mean_key]["ham_mean"]
            result[:, :, i] += shift

    # Contrast adjustment in LAB L-channel
    result_u8 = np.clip(result, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(result_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    if "contrast_rms" in params:
        ham_m = params["contrast_rms"]["ham_mean"]
        pad_m = params["contrast_rms"]["pad_mean"]
        if reverse:
            scale = np.clip(ham_m / (pad_m + 1e-9), 0.5, 1.5)
        else:
            scale = np.clip(pad_m / (ham_m + 1e-9), 0.5, 1.5)
        l_mean = lab[:, :, 0].mean()
        lab[:, :, 0] = (lab[:, :, 0] - l_mean) * scale + l_mean
    result = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    # Sharpness
    if "sharpness_var_laplacian" in params:
        scale = params["sharpness_var_laplacian"]["scale"]
        if reverse:
            scale = 1.0 / (scale + 1e-9)
        img_u8 = np.clip(result, 0, 255).astype(np.uint8)
        if scale < 0.8:
            sigma = min(2.0, (1 - scale) * 3)
            result = cv2.GaussianBlur(img_u8, (5, 5), sigma).astype(np.float32)
        elif scale > 1.2:
            blurred = cv2.GaussianBlur(img_u8, (5, 5), 1.0).astype(np.float32)
            amount = min(0.8, (scale - 1.0) * 0.25)
            result = img_u8.astype(np.float32) + amount * (img_u8.astype(np.float32) - blurred)

    # Noise
    if "noise_variance" in params:
        if reverse:
            current_var = params["noise_variance"]["pad_mean"]
            target_var  = params["noise_variance"]["ham_mean"]
        else:
            current_var = params["noise_variance"]["ham_mean"]
            target_var  = params["noise_variance"]["pad_mean"]
        extra_var = max(0, target_var - current_var)
        if extra_var > 1.0:
            noise = np.random.normal(0, np.sqrt(extra_var), result.shape).astype(np.float32)
            result = result + noise

    return np.clip(result, 0, 255).astype(np.uint8)
