# config.py — Central configuration for all paths, diseases, and settings
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")

HAM_DIR         = os.path.join(DATA_DIR, "HAM10000")
HAM_IMG_DIRS    = [
    os.path.join(HAM_DIR, "HAM10000_images_part_1"),
    os.path.join(HAM_DIR, "HAM10000_images_part_2"),
]
HAM_META        = os.path.join(HAM_DIR, "HAM10000_metadata.csv")

PAD_DIR         = os.path.join(DATA_DIR, "images")
PAD_IMG_DIRS    = [
    os.path.join(PAD_DIR, "imgs_part_1"),
    os.path.join(PAD_DIR, "imgs_part_2"),
    os.path.join(PAD_DIR, "imgs_part_3"),
]
PAD_META        = os.path.join(PAD_DIR, "zr7vgbcyr2-1", "metadata.csv")

OUTPUTS_DIR     = os.environ.get("MELANOMA_OUTPUT_DIR") or os.path.join(BASE_DIR, "outputs")
FEATURES_DIR    = os.path.join(OUTPUTS_DIR, "features")
PLOTS_DIR       = os.path.join(OUTPUTS_DIR, "plots")
TRANSFORMED_DIR = os.path.join(OUTPUTS_DIR, "transformed")
RESULTS_DIR     = os.path.join(OUTPUTS_DIR, "results")
MODELS_DIR      = os.path.join(BASE_DIR, "models")

# ── Disease Mapping ────────────────────────────────────────────────────────────
# HAM label → PAD label → display name
DISEASE_MAP = {
    "mel":   ("MEL", "Melanoma"),
    "bcc":   ("BCC", "Basal Cell Carcinoma"),
    "nv":    ("NEV", "Nevus"),
    "akiec": ("ACK", "Actinic Keratosis"),
}
HAM_DISEASES = list(DISEASE_MAP.keys())
PAD_DISEASES = [v[0] for v in DISEASE_MAP.values()]
DISEASE_NAMES = {k: v[1] for k, v in DISEASE_MAP.items()}

# ── Sampling ───────────────────────────────────────────────────────────────────
SAMPLE_PER_DISEASE = 99999  # extract all available images
RANDOM_SEED        = 42

# ── Feature Extraction ─────────────────────────────────────────────────────────
GLCM_DISTANCES  = [1, 3]
GLCM_ANGLES     = [0, 1.5708]   # 0°, 90°
LBP_RADIUS      = 3
LBP_N_POINTS    = 24
TARGET_SIZE     = (224, 224)    # resize for feature extraction

# ── Deep Learning ──────────────────────────────────────────────────────────────
DL_MODEL        = "efficientnet_b0"
BATCH_SIZE      = 32
NUM_EPOCHS      = 30
LEARNING_RATE   = 1e-4
NUM_WORKERS     = 0             # Windows safe
TEST_SIZE       = 0.2
VAL_SIZE        = 0.1

# ── Visualisation ──────────────────────────────────────────────────────────────
FIGURE_DPI      = 150
PALETTE         = {
    "HAM10000":  "#3b82f6",
    "PAD-UFES":  "#f97316",
    "Transformed": "#10b981",
}
