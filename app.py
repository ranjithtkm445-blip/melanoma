# app.py — Streamlit dashboard for Disease-wise Statistical Domain Adaptation
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

# ── Load saved dataset paths (settings.json) before importing config ───────────
_SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")

def _load_settings() -> dict:
    if os.path.exists(_SETTINGS_FILE):
        try:
            with open(_SETTINGS_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def _save_settings(d: dict):
    with open(_SETTINGS_FILE, "w") as f:
        json.dump(d, f, indent=2)

_settings = _load_settings()

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

import config as _cfg

# Override dataset paths from settings — use auto-detected paths if available
if _settings.get("ham_dir"):
    _cfg.HAM_DIR  = _settings["ham_dir"]
    _cfg.HAM_META = _settings.get("ham_meta") or os.path.join(_settings["ham_dir"], "HAM10000_metadata.csv")
    _cfg.HAM_IMG_DIRS = _settings.get("ham_img_dirs") or [
        os.path.join(_settings["ham_dir"], "HAM10000_images_part_1"),
        os.path.join(_settings["ham_dir"], "HAM10000_images_part_2"),
    ]

if _settings.get("pad_dir"):
    _cfg.PAD_DIR  = _settings["pad_dir"]
    _cfg.PAD_META = _settings.get("pad_meta") or os.path.join(_settings["pad_dir"], "zr7vgbcyr2-1", "metadata.csv")
    _cfg.PAD_IMG_DIRS = _settings.get("pad_img_dirs") or [
        os.path.join(_settings["pad_dir"], "imgs_part_1"),
        os.path.join(_settings["pad_dir"], "imgs_part_2"),
        os.path.join(_settings["pad_dir"], "imgs_part_3"),
    ]

from config import (
    HAM_DISEASES, DISEASE_NAMES, PALETTE,
)
from src.data_loader import load_ham_paths, read_image
from src.transformer import transform_image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Domain Adaptation — Skin Lesion",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stSidebar"] { background:#0f1117; }
[data-testid="stSidebar"] * { color:#e0e0e0 !important; }
[data-testid="metric-container"] {
    background:#1a1d27; border:1px solid #2e3142;
    border-radius:8px; padding:12px 16px;
}
[data-testid="stMetricLabel"]  { color:#8b8fa8 !important; font-size:0.72rem;
    text-transform:uppercase; letter-spacing:0.08em; }
[data-testid="stMetricValue"]  { color:#e8eaf6 !important; font-size:1.4rem; font-weight:600; }
.section-label { font-size:0.7rem; letter-spacing:0.12em; text-transform:uppercase;
    color:#6b7280; font-weight:600; margin-bottom:8px; }
.phase-box { background:#1a1d27; border:1px solid #2e3142; border-radius:10px;
    padding:18px 22px; margin-bottom:12px; }
hr { border-color:#2e3142 !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    _dermo_name = os.path.basename(_settings.get("ham_dir", "Dermoscopic")) or "Dermoscopic"
    _smart_name = os.path.basename(_settings.get("pad_dir", "Smartphone")) or "Smartphone"
    st.markdown("## 🔬 Domain Adaptation")
    st.markdown(f"**{_dermo_name}** → **{_smart_name}**")
    st.divider()
    page = st.radio("Navigate", [
        "Setup & Run",
        "Image Converter",
    ])
    st.divider()
    # Show dataset status in sidebar
    ham_ok = bool(_settings.get("ham_dir") and os.path.exists(_settings.get("ham_dir", "")))
    pad_ok = bool(_settings.get("pad_dir") and os.path.exists(_settings.get("pad_dir", "")))
    st.markdown(f"{'✅' if ham_ok else '❌'} Dermoscopic dataset")
    st.markdown(f"{'✅' if pad_ok else '❌'} Smartphone dataset")
    disease_map_ok = bool(_settings.get("disease_map"))
    st.markdown(f"{'✅' if disease_map_ok else '❌'} Disease matching")


# ── Helpers ────────────────────────────────────────────────────────────────────
def _out_base():
    """Return the output root — smartphone folder if set, else default outputs/."""
    return _settings.get("pad_dir") or _cfg.OUTPUTS_DIR

def load_results(disease: str, fname: str):
    path = os.path.join(_out_base(), "results", disease, fname)
    return pd.read_csv(path) if os.path.exists(path) else None


def load_features(disease: str, domain: str):
    path = os.path.join(_out_base(), "features", disease, f"{domain}_all_features.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def show_plot(disease: str, name: str):
    path = os.path.join(_out_base(), "plots", disease, f"{name}.png")
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.info(f"Plot not found — run the corresponding phase first.")


def load_params(disease: str):
    path = os.path.join(_out_base(), "results", disease, "transform_params.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 0 — SETUP & BASELINE
# ══════════════════════════════════════════════════════════════════════════════
if page == "Setup & Run":
    st.markdown("## Setup & Run")
    st.caption("Configure datasets → match diseases → run all phases → view results.")

    step = st.radio(
        "Step",
        [
            "Step 1 — Dataset Paths",
            "Step 2 — Disease Matching",
            "Step 3 — Run Phases",
            "Step 4 — Results",
        ],
        horizontal=True,
    )
    st.markdown("---")

    def _pick_folder(title="Select Folder"):
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            root.update()
            folder = filedialog.askdirectory(title=title, parent=root)
            root.destroy()
            return folder if folder else None
        except Exception as e:
            st.error(f"Folder picker failed: {e}")
            return None

    if step == "Step 1 — Dataset Paths":
        st.markdown("### Step 1 — Dataset Paths")
        st.caption("Select the folders where your datasets are stored on this PC. Settings are saved automatically.")
        st.markdown("---")

        def _scan_folder(path: str):
            """Scan any dataset folder — finds CSVs and image locations automatically."""
            path = os.path.normpath(path)
            if not os.path.exists(path):
                return None, [], []
            all_items = os.listdir(path)
            exts = (".jpg", ".jpeg", ".png")

            # Find CSVs — root level and one level deep
            csvs = [f for f in all_items if f.lower().endswith(".csv")]
            for d in all_items:
                dp = os.path.join(path, d)
                if os.path.isdir(dp):
                    try:
                        for f in os.listdir(dp):
                            if f.lower().endswith(".csv"):
                                csvs.append(os.path.join(d, f))
                    except Exception:
                        pass

            # Find image locations:
            # 1. images directly in root folder
            # 2. subfolders containing images
            img_dirs = []
            root_imgs = [f for f in all_items if f.lower().endswith(exts)]
            if root_imgs:
                img_dirs.append(".")   # images are in root itself
            for d in all_items:
                dp = os.path.join(path, d)
                if os.path.isdir(dp):
                    try:
                        sub = os.listdir(dp)
                        if any(f.lower().endswith(exts) for f in sub):
                            img_dirs.append(d)
                    except Exception:
                        pass

            return path, csvs, img_dirs

        # ── Dermoscopic ───────────────────────────────────────────────────────
        st.markdown("### Dermoscopic Dataset")
        st.caption("Point to the root folder of your dermoscopic dataset. The app will detect the metadata CSV and image folders automatically.")

        if "ham_picked" not in st.session_state:
            st.session_state["ham_picked"] = _settings.get("ham_dir", "")
        ham_dir_input = st.text_input(
            "Dermoscopic dataset folder path",
            value=st.session_state["ham_picked"],
            placeholder=r"e.g. D:\melanoma\data\HAM10000",
        )
        if st.button("Browse Dermoscopic Folder", key="ham_browse"):
            chosen = _pick_folder("Select Dermoscopic Dataset Folder")
            if chosen:
                st.session_state["ham_picked"] = chosen
                st.rerun()

        ham_meta_detected = ""
        ham_img_dirs_detected = []
        if ham_dir_input:
            _hp, _hcsvs, _hdirs = _scan_folder(ham_dir_input)
            if _hp is None:
                st.error(f"Folder not found: `{ham_dir_input}`")
            else:
                ham_meta_detected     = os.path.join(_hp, _hcsvs[0]) if _hcsvs else ""
                ham_img_dirs_detected = [os.path.join(_hp, d) for d in _hdirs if d != "."]
                c1, c2 = st.columns(2)
                c1.markdown(f"{'✅' if _hcsvs else '❌'} Metadata: `{_hcsvs[0] if _hcsvs else 'not found'}`")
                c2.markdown(f"{'✅' if _hdirs else '❌'} Image folders: {', '.join([f'`{d}/`' for d in _hdirs[:3]])}")
                # Preview sample images
                all_imgs = []
                for d in (_hdirs if _hdirs else ["."]):
                    folder = _hp if d == "." else os.path.join(_hp, d)
                    try:
                        for f in os.listdir(folder):
                            if f.lower().endswith((".jpg",".jpeg",".png")):
                                all_imgs.append(os.path.join(folder, f))
                        if len(all_imgs) >= 8:
                            break
                    except Exception:
                        pass
                if all_imgs:
                    st.markdown(f"**Preview** — {len(all_imgs[:8])} sample images from your dataset:")
                    cols = st.columns(4)
                    for i, img_path in enumerate(all_imgs[:8]):
                        cols[i % 4].image(img_path, use_container_width=True,
                                           caption=os.path.basename(img_path))

        st.markdown("---")

        # ── Smartphone ────────────────────────────────────────────────────────
        st.markdown("### Smartphone Dataset")
        st.caption("Point to the root folder of your smartphone dataset. The app will detect the metadata CSV and image folders automatically.")

        if "pad_picked" not in st.session_state:
            st.session_state["pad_picked"] = _settings.get("pad_dir", "")
        pad_dir_input = st.text_input(
            "Smartphone dataset folder path",
            value=st.session_state["pad_picked"],
            placeholder=r"e.g. D:\melanoma\data\images",
        )
        if st.button("Browse Smartphone Folder", key="pad_browse"):
            chosen = _pick_folder("Select Smartphone Dataset Folder")
            if chosen:
                st.session_state["pad_picked"] = chosen
                st.rerun()

        pad_meta_detected = ""
        pad_img_dirs_detected = []
        if pad_dir_input:
            _pp, _pcsvs, _pdirs = _scan_folder(pad_dir_input)
            if _pp is None:
                st.error(f"Folder not found: `{pad_dir_input}`")
            else:
                pad_meta_detected     = os.path.join(_pp, _pcsvs[0]) if _pcsvs else ""
                pad_img_dirs_detected = [os.path.join(_pp, d) for d in _pdirs if d != "."]
                c1, c2 = st.columns(2)
                c1.markdown(f"{'✅' if _pcsvs else '❌'} Metadata: `{_pcsvs[0] if _pcsvs else 'not found'}`")
                c2.markdown(f"{'✅' if _pdirs else '❌'} Image folders: {', '.join([f'`{d}/`' for d in _pdirs[:3]])}")
                # Preview sample images
                all_imgs = []
                for d in (_pdirs if _pdirs else ["."]):
                    folder = _pp if d == "." else os.path.join(_pp, d)
                    try:
                        for f in os.listdir(folder):
                            if f.lower().endswith((".jpg",".jpeg",".png")):
                                all_imgs.append(os.path.join(folder, f))
                        if len(all_imgs) >= 8:
                            break
                    except Exception:
                        pass
                if all_imgs:
                    st.markdown(f"**Preview** — {len(all_imgs[:8])} sample images from your dataset:")
                    cols = st.columns(4)
                    for i, img_path in enumerate(all_imgs[:8]):
                        cols[i % 4].image(img_path, use_container_width=True,
                                           caption=os.path.basename(img_path))

        st.markdown("---")
        if st.button("💾  Save Dataset Paths", type="primary", use_container_width=True):
            updated = dict(_settings)
            if ham_dir_input:
                updated["ham_dir"]      = ham_dir_input
                updated["ham_meta"]     = ham_meta_detected
                updated["ham_img_dirs"] = ham_img_dirs_detected
            if pad_dir_input:
                updated["pad_dir"]      = pad_dir_input
                updated["pad_meta"]     = pad_meta_detected
                updated["pad_img_dirs"] = pad_img_dirs_detected
            _save_settings(updated)
            st.success("Paths saved. Please **restart the app** for changes to take effect.")

        st.info(
            "**Already configured?** If your datasets are already in their default locations, "
            "no changes are needed — the app uses them automatically."
        )


    elif step == "Step 2 — Disease Matching":
        st.markdown("### Step 2 — Disease Matching")
        st.caption("Map each disease label from your Dermoscopic dataset to the corresponding label in your Smartphone dataset.")

        ham_dir = os.path.normpath(_settings.get("ham_dir", _cfg.HAM_DIR))
        pad_dir = os.path.normpath(_settings.get("pad_dir", _cfg.PAD_DIR))

        if not os.path.exists(ham_dir) or not os.path.exists(pad_dir):
            st.error("Dataset paths are not configured. Go to Step 1 first.")
            st.stop()

        def _get_labels(folder, saved_meta=""):
            """Get disease labels from CSV metadata or from subfolder names."""
            meta_path = saved_meta or ""
            # Try CSV first
            if meta_path and os.path.exists(meta_path):
                try:
                    df = pd.read_csv(meta_path)
                    for col in ["dx", "diagnostic", "label", "class", "disease", "category"]:
                        if col in df.columns:
                            labels = sorted(df[col].dropna().unique().tolist())
                            counts = df[col].value_counts().to_dict()
                            return "csv", col, labels, counts, df
                    # use first non-numeric column
                    for col in df.columns:
                        if df[col].dtype == object:
                            labels = sorted(df[col].dropna().unique().tolist())
                            counts = df[col].value_counts().to_dict()
                            return "csv", col, labels, counts, df
                except Exception:
                    pass
            # Fallback: subfolder names as labels
            try:
                exts = (".jpg", ".jpeg", ".png")
                subdirs = []
                for d in os.listdir(folder):
                    dp = os.path.join(folder, d)
                    if os.path.isdir(dp):
                        n = sum(1 for f in os.listdir(dp) if f.lower().endswith(exts))
                        if n > 0:
                            subdirs.append((d, n))
                if subdirs:
                    labels = sorted([d for d, _ in subdirs])
                    counts = {d: n for d, n in subdirs}
                    return "folder", "subfolder", labels, counts, None
                # No subfolders — images are directly in root; folder name = label
                root_imgs = sum(1 for f in os.listdir(folder) if f.lower().endswith(exts))
                if root_imgs > 0:
                    label = os.path.basename(folder)
                    return "root", "root", [label], {label: root_imgs}, None
            except Exception:
                pass
            return None, None, [], {}, None

        ham_mode, ham_col, ham_labels, ham_counts, ham_df = _get_labels(
            ham_dir, _settings.get("ham_meta", ""))
        pad_mode, pad_col, pad_labels, pad_counts, pad_df = _get_labels(
            pad_dir, _settings.get("pad_meta", ""))

        if not ham_labels:
            st.error("Could not detect disease labels from Dermoscopic dataset. Check Step 1.")
            st.stop()
        if not pad_labels:
            st.error("Could not detect disease labels from Smartphone dataset. Check Step 1.")
            st.stop()

        ham_display = os.path.basename(ham_dir) or "Dermoscopic Dataset"
        pad_display = os.path.basename(pad_dir) or "Smartphone Dataset"

        col_h, col_p = st.columns(2)
        with col_h:
            st.markdown(f"#### {ham_display}")
            src = f"CSV column: `{ham_col}`" if ham_mode == "csv" else "Detected from subfolders"
            st.caption(f"Dermoscopic  ·  {src}")
            for lbl in ham_labels:
                st.markdown(f"- **{lbl}** — {ham_counts.get(lbl, 0)} images")
        with col_p:
            st.markdown(f"#### {pad_display}")
            src = f"CSV column: `{pad_col}`" if pad_mode == "csv" else "Detected from subfolders"
            st.caption(f"Smartphone  ·  {src}")
            for lbl in pad_labels:
                count = pad_counts.get(lbl, 0)
                st.markdown(f"- **{lbl}** — {count} images")

        st.markdown("---")
        st.markdown(f"#### Match {ham_display} → {pad_display}")
        st.caption(f"For each {ham_display} label, select the matching {pad_display} label. Select **— Skip —** to exclude.")

        saved_map = _settings.get("disease_map", {})

        def _guess(ham_lbl, pad_lbls):
            h = ham_lbl.lower()
            for p in pad_lbls:
                if h in p.lower() or p.lower() in h:
                    return p
            return None

        pad_options = ["— Skip —"] + pad_labels
        new_map = {}
        used_pad = []

        for ham_lbl in ham_labels:
            default = saved_map.get(ham_lbl) or _guess(ham_lbl, pad_labels)
            default_idx = pad_options.index(default) if default in pad_options else 0
            r1, r2, r3 = st.columns([2, 1, 2])
            r1.markdown(f"**{ham_lbl}**")
            r2.markdown("→")
            chosen_pad = r3.selectbox(
                f"Match for {ham_lbl}", pad_options, index=default_idx,
                key=f"dm_{ham_lbl}", label_visibility="collapsed",
            )
            if chosen_pad != "— Skip —":
                new_map[ham_lbl] = chosen_pad
                used_pad.append(chosen_pad)

        unmapped = [p for p in pad_labels if p not in used_pad]
        if unmapped:
            st.warning(f"Smartphone labels not matched: **{', '.join(unmapped)}**")

        st.markdown("---")
        st.markdown("#### Disease Display Names *(optional)*")
        st.caption("Human-readable name used throughout the app.")
        saved_names = _settings.get("disease_names", {})
        display_names = {}
        for ham_lbl, pad_lbl in new_map.items():
            name = st.text_input(
                f"Display name for {ham_lbl} → {pad_lbl}",
                value=saved_names.get(ham_lbl, ham_lbl.upper()),
                key=f"dn_{ham_lbl}",
            )
            display_names[ham_lbl] = name

        st.markdown("---")
        if st.button("💾  Save Disease Matching", type="primary", use_container_width=True):
            updated = dict(_settings)
            updated["disease_map"]   = new_map
            updated["disease_names"] = display_names
            updated["ham_label_col"] = ham_col
            updated["pad_label_col"] = pad_col
            updated["ham_label_mode"] = ham_mode
            updated["pad_label_mode"] = pad_mode
            _save_settings(updated)
            st.success(f"Matched {len(new_map)} disease(s) saved.")

        if new_map:
            st.markdown("#### Current Mapping")
            preview_rows = [
                {"Dermoscopic Label": h, "Smartphone Label": p, "Display Name": display_names.get(h, h)}
                for h, p in new_map.items()
            ]
            st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

    elif step == "Step 3 — Run Phases":
        st.markdown("### Step 3 — Run Phases")
        st.caption("Run each phase in order. Phases must complete before the next begins.")
        import subprocess, threading, time as _time

        # ── Session state init ─────────────────────────────────────────────
        _PHASE_LOG_STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_phase_results.json")

        def _load_phase_results():
            try:
                with open(_PHASE_LOG_STORE, "r", encoding="utf-8") as _f:
                    return json.load(_f)
            except Exception:
                return {}

        def _save_phase_result(ph_num, text):
            store = _load_phase_results()
            store[str(ph_num)] = text
            with open(_PHASE_LOG_STORE, "w", encoding="utf-8") as _f:
                json.dump(store, _f, ensure_ascii=False, indent=2)

        for _k, _v in [
            ("pl_running",        False),
            ("pl_proc",           None),
            ("pl_log_fh",         None),
            ("pl_cur_ph",         None),
            ("pl_phase_num",      None),
            ("pl_saved_out",      {}),
            ("pl_run_all_queue",  []),
        ]:
            if _k not in st.session_state:
                st.session_state[_k] = _v

        disease_map   = _settings.get("disease_map", {})
        disease_names = _settings.get("disease_names", {})

        if not disease_map:
            st.error("Complete Step 2 — Disease Matching first.")
            st.stop()

        disease_options = {disease_names.get(h, h.upper()): h for h in disease_map.keys()}
        selected_display = st.selectbox(
            "Select Disease", list(disease_options.keys()),
            disabled=st.session_state["pl_running"],
        )
        disease_key = disease_options[selected_display]

        # ── Output folder = smartphone dataset folder ──────────────────────
        pad_dir    = _settings.get("pad_dir", _cfg.PAD_DIR)
        output_dir = pad_dir
        st.info(f"📁 Results will be saved to smartphone folder: `{output_dir}`")
        st.markdown("---")

        feat_dir    = os.path.join(output_dir, "features", disease_key)
        results_dir = os.path.join(output_dir, "results",  disease_key)
        trans_dir   = os.path.join(output_dir, "transformed", disease_key)

        phases = [
            {"num": 0, "label": "Phase 0 — Baseline Characterisation",
             "desc": "Extract baseline features from both datasets",
             "done_check": os.path.join(feat_dir, "HAM_features.csv"),
             "fn": "run_phase0", "module": "phase0_baseline"},
            {"num": 1, "label": "Phase 1 — Full Feature Extraction",
             "desc": "Extract all imaging features (Dermoscopic + Smartphone)",
             "done_check": os.path.join(feat_dir, "HAM_all_features.csv"),
             "fn": "run_phase1", "module": "phase1_extract"},
            {"num": 2, "label": "Phase 2 — Statistical Comparison",
             "desc": "Compare feature distributions between datasets",
             "done_check": os.path.join(results_dir, "comparison.csv"),
             "fn": "run_phase2", "module": "phase2_compare"},
            {"num": 3, "label": "Phase 3 — Learn Transformation",
             "desc": "Compute disease-wise transformation parameters",
             "done_check": os.path.join(results_dir, "transform_params.json"),
             "fn": "run_phase3", "module": "phase3_learn"},
            {"num": 4, "label": "Phase 4 — Apply Transformation",
             "desc": "Transform all Dermoscopic images to Smartphone style",
             "done_check": os.path.join(feat_dir, "TRANSFORMED_features.csv"),
             "fn": "run_phase4", "module": "phase4_transform"},
            {"num": 5, "label": "Phase 5 — Medical Validation",
             "desc": "Validate that medical features are preserved",
             "done_check": os.path.join(results_dir, "medical_validation.csv"),
             "fn": "run_phase5", "module": "phase5_medical_val"},
            {"num": 6, "label": "Phase 6 — Statistical Validation",
             "desc": "Validate statistical closeness to Smartphone domain",
             "done_check": os.path.join(results_dir, "statistical_validation.csv"),
             "fn": "run_phase6", "module": "phase6_statistical_val"},
        ]

        _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        _LOG_FILE = os.path.join(_BASE_DIR, "_phase_log.txt")

        import re as _re

        def _parse_progress(text: str):
            ds, done_n, total_n = "", 0, 0
            for line in text.splitlines():
                # tqdm lines contain "desc: N%|..." — extract desc and N/total
                m_tqdm = _re.match(r'\s*(.+?):\s+\d+%\|.*\|\s*(\d+)/(\d+)', line)
                if m_tqdm:
                    ds      = m_tqdm.group(1).strip()
                    done_n  = int(m_tqdm.group(2))
                    total_n = int(m_tqdm.group(3))
                    continue
                # fallback: any N/total pattern
                m = _re.search(r'(\d+)/(\d+)', line)
                if m:
                    done_n  = int(m.group(1))
                    total_n = int(m.group(2))
            return ds, done_n, total_n

        def _start_phase(ph, disease):
            """Launch subprocess and store handle — no threads."""
            script = (
                f"import sys, os\n"
                f"sys.path.insert(0, r'{_BASE_DIR}')\n"
                f"from {ph['module']} import {ph['fn']}\n"
                f"{ph['fn']}('{disease}')\n"
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["MELANOMA_OUTPUT_DIR"] = output_dir
            log = open(_LOG_FILE, "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", script],
                stdout=log, stderr=log, env=env,
            )
            st.session_state["pl_proc"]     = proc
            st.session_state["pl_log_fh"]   = log
            st.session_state["pl_cur_ph"]   = ph

        if st.session_state["pl_running"]:
            running_num   = st.session_state["pl_phase_num"]
            running_label = next((p["label"] for p in phases if p["num"] == running_num), "")
            proc          = st.session_state.get("pl_proc")

            # Check if process finished
            finished = (proc is None) or (proc.poll() is not None)
            if finished and proc is not None:
                # 1. Close the log file handle FIRST so OS flushes write buffers
                try:
                    fh = st.session_state.get("pl_log_fh")
                    if fh and not fh.closed:
                        fh.flush()
                        fh.close()
                except Exception:
                    pass
                # 2. Wait for process to fully exit
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
                # 3. Read the log file now that it is fully flushed
                try:
                    with open(_LOG_FILE, "r", encoding="utf-8", errors="replace") as _f:
                        final = _f.read()
                except Exception:
                    final = ""
                st.session_state["pl_saved_out"][running_num] = final
                _save_phase_result(running_num, final)
                st.session_state["pl_proc"]    = None
                st.session_state["pl_log_fh"]  = None
                st.session_state["pl_cur_ph"]  = None
                # Start next in queue or stop
                if st.session_state["pl_run_all_queue"]:
                    next_ph = st.session_state["pl_run_all_queue"].pop(0)
                    st.session_state["pl_phase_num"] = next_ph["num"]
                    _start_phase(next_ph, disease_key)
                else:
                    st.session_state["pl_running"] = False
                st.rerun()

        st.markdown(f"### Pipeline for **{selected_display}**")

        # read live log once for the whole loop
        _live_out_global = ""
        if st.session_state["pl_running"]:
            try:
                fh = st.session_state.get("pl_log_fh")
                if fh:
                    fh.flush()
                with open(_LOG_FILE, "r", encoding="utf-8", errors="replace") as _f:
                    _live_out_global = _f.read()
            except Exception:
                pass

        for ph in phases:
            done   = os.path.exists(ph["done_check"])
            is_running_this = (st.session_state["pl_running"] and
                               st.session_state["pl_phase_num"] == ph["num"])
            icon   = "🔄" if is_running_this else ("✅" if done else "⏳")
            c1, c2, c3 = st.columns([0.5, 4, 2])
            c1.markdown(f"## {icon}")
            c2.markdown(f"**{ph['label']}**\n\n{ph['desc']}")
            run_btn = c3.button(
                "▶ Run",
                key=f"run_ph{ph['num']}",
                type="primary",
                use_container_width=True,
                disabled=st.session_state["pl_running"],
            )

            # Show progress inline below this phase if it is currently running
            if is_running_this:
                proc = st.session_state.get("pl_proc")
                ds, done_n, total_n = _parse_progress(_live_out_global)
                hdr_col, stop_col = st.columns([5, 1])
                hdr_col.markdown(f"**Running: {ph['label']}**")
                if stop_col.button("⏹ Stop", type="primary", use_container_width=True, key="stop_btn"):
                    if proc:
                        proc.terminate()
                    try:
                        fh = st.session_state.get("pl_log_fh")
                        if fh: fh.close()
                    except Exception:
                        pass
                    st.session_state["pl_running"]       = False
                    st.session_state["pl_run_all_queue"] = []
                    st.session_state["pl_proc"]          = None
                    st.session_state["pl_log_fh"]        = None
                    st.warning("Stopped.")
                    st.rerun()
                if total_n > 0:
                    ds_str = f"Dataset: **{ds}**  —  " if ds else ""
                    st.markdown(f"{ds_str}Images processed: **{done_n} / {total_n}**")
                    st.progress(done_n / total_n)
                else:
                    st.markdown("Starting...")
                    st.progress(0.0)
                if _live_out_global:
                    noise = ["it/s]", "UserWarning", "warnings.warn", "File \"",
                             "loky", "subprocess.run", "context.py", "_execute_child",
                             "CreateProcess", "Popen"]
                    keep = [l.strip() for l in _live_out_global.splitlines()
                            if l.strip() and not any(x in l for x in noise)]
                    if keep:
                        st.code("\n".join(keep[-20:]), language="")

            _disk_results = _load_phase_results()
            saved = (st.session_state["pl_saved_out"].get(ph["num"])
                     or _disk_results.get(str(ph["num"])))
            if saved and not is_running_this:
                saved_lines = [l.strip() for l in saved.splitlines()
                               if l.strip() and any(x in l for x in [
                                   "Saved:", "saved to:", "Plots saved", "complete", "Complete",
                                   "SKIP", "rows ×"
                               ]) and not any(x in l for x in ["it/s]", "|", "loky"])]
                st.success(f"✅ {ph['label']} — Completed Successfully")
                if saved_lines:
                    for sl in saved_lines:
                        st.info(f"📁 {sl}")
            st.markdown('<hr style="margin:6px 0;border-color:#2e3142">', unsafe_allow_html=True)
            if run_btn and not st.session_state["pl_running"]:
                st.session_state["pl_running"]       = True
                st.session_state["pl_phase_num"]     = ph["num"]
                st.session_state["pl_run_all_queue"] = []
                _start_phase(ph, disease_key)
                st.rerun()

        # Keep refreshing while a phase is running
        if st.session_state["pl_running"]:
            _time.sleep(1.0)
            st.rerun()

        st.markdown("---")
        if st.button("Run All Phases", type="primary", use_container_width=True,
                     disabled=st.session_state["pl_running"]):
            pending = [p for p in phases if not os.path.exists(p["done_check"])]
            if not pending:
                st.info("All phases already complete.")
            else:
                st.session_state["pl_run_all_queue"] = pending[1:]
                st.session_state["pl_running"]       = True
                st.session_state["pl_phase_num"]     = pending[0]["num"]
                _start_phase(pending[0], disease_key)
                st.rerun()

    elif step == "Step 4 — Results":
        st.markdown("### Step 4 — Results")
        st.caption("Review outputs from completed phases.")

        disease_map_cfg   = _settings.get("disease_map", {})
        disease_names_cfg = _settings.get("disease_names", {})

        if not disease_map_cfg:
            st.warning("Complete Steps 1 and 2 first, then run phases in Step 3.")
        else:
            disease_opts = {disease_names_cfg.get(h, h.upper()): h for h in disease_map_cfg}
            sel_disp = st.selectbox("Disease", list(disease_opts.keys()), key="res_d")
            disease  = disease_opts[sel_disp]
            st.divider()

            st.markdown("#### Phase 0 — Baseline")
            ham_df = load_features(disease, "HAM")
            pad_df = load_features(disease, "PAD")
            if ham_df is not None and pad_df is not None:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Dermoscopic Images",     len(ham_df))
                c2.metric("Smartphone Images",      len(pad_df))
                c3.metric("Dermoscopic Brightness", f"{ham_df['brightness_mean'].mean():.1f}")
                c4.metric("Smartphone Brightness",  f"{pad_df['brightness_mean'].mean():.1f}")
                st.markdown("**Feature Histograms** — Dermoscopic vs Smartphone distribution")
                show_plot(disease, "feature_histograms")
                st.markdown("**Box Plots** — Feature spread comparison")
                show_plot(disease, "boxplots")
                c_pca, c_tsne = st.columns(2)
                with c_pca:
                    st.markdown("**PCA**")
                    show_plot(disease, "pca")
                with c_tsne:
                    st.markdown("**t-SNE**")
                    show_plot(disease, "tsne")
            else:
                st.info("No baseline data — run Phase 0 in Step 3.")

            st.divider()
            st.markdown("#### Phase 4 — Transformed Images")
            trans_dir_res = os.path.join(_out_base(), "transformed", disease)
            if os.path.exists(trans_dir_res):
                trans_files = sorted([f for f in os.listdir(trans_dir_res)
                               if f.lower().endswith((".jpg", ".jpeg", ".png"))])
                st.success(f"{len(trans_files)} transformed images saved to `{trans_dir_res}`")

                # Load HAM metadata for lookup
                ham_meta = None
                try:
                    ham_meta = pd.read_csv(_cfg.HAM_META)
                    ham_meta["image_id"] = ham_meta["image_id"].astype(str)
                except Exception:
                    pass

                if trans_files:
                    n_show = st.slider("Images to preview", 4, min(20, len(trans_files)), 8, key="trans_preview_n")
                    cols = st.columns(4)
                    for i, fname in enumerate(trans_files[:n_show]):
                        img_id = os.path.splitext(fname)[0]
                        with cols[i % 4]:
                            st.image(os.path.join(trans_dir_res, fname), use_container_width=True)
                            if ham_meta is not None:
                                row = ham_meta[ham_meta["image_id"] == img_id]
                                if not row.empty:
                                    r = row.iloc[0]
                                    st.caption(
                                        f"**{img_id}**  \n"
                                        f"Age: {r.get('age','—')} · Sex: {r.get('sex','—')}  \n"
                                        f"Location: {r.get('localization','—')}  \n"
                                        f"Diagnosis: {r.get('dx','—')} ({r.get('dx_type','—')})"
                                    )
                                else:
                                    st.caption(img_id)
                            else:
                                st.caption(img_id)
            else:
                st.info("No transformed images yet — run Phase 4 in Step 3.")

            st.divider()
            st.markdown("#### Phase 2 — Statistical Comparison")
            df2 = load_results(disease, "domain_comparison.csv")
            if df2 is not None:
                sig = df2[df2["Significant"]] if "Significant" in df2.columns else df2
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Features",       len(df2))
                c2.metric("Significant (p<0.05)", len(sig))
                c3.metric("Mean Cohen d",         f"{df2['Cohen_d'].abs().mean():.3f}")
                st.dataframe(df2.head(20), use_container_width=True, hide_index=True)
            else:
                st.info("No comparison data — run Phase 2 in Step 3.")

            st.divider()
            st.markdown("#### Phase 5 — Medical Validation")
            df5 = load_results(disease, "medical_validation.csv")
            if df5 is not None:
                preserved = (df5["Delta_pct"] < 5).sum()
                c1, c2, c3 = st.columns(3)
                c1.metric("Features Checked", len(df5))
                c2.metric("Preserved",        preserved)
                c3.metric("Avg Change",       f"{df5['Delta_pct'].mean():.2f}%")
                st.dataframe(df5, use_container_width=True, hide_index=True)
            else:
                st.info("No medical validation data — run Phase 5 in Step 3.")

            st.divider()
            st.markdown("#### Phase 6 — Statistical Validation")
            df6 = load_results(disease, "statistical_validation.csv")
            if df6 is not None:
                improved   = (df6["Improvement"] > 0).sum()
                avg_before = df6["Cohen_d_before"].abs().mean()
                avg_after  = df6["Cohen_d_after"].abs().mean()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Features",      len(df6))
                c2.metric("Improved",      improved)
                c3.metric("Before",        f"{avg_before:.3f}")
                c4.metric("After",         f"{avg_after:.3f}", delta=f"{avg_after - avg_before:+.3f}")
                show_plot(disease, "transformation_comparison")
                st.dataframe(df6.sort_values("Improvement", ascending=False), use_container_width=True, hide_index=True)
            else:
                st.info("No statistical validation data — run Phase 6 in Step 3.")


elif page == "Image Converter":
    st.markdown("## Phase 7 — Disease-wise Image Converter")
    st.divider()

    # ── Direction toggle ───────────────────────────────────────────
    ham_dir_name = os.path.basename(_settings.get("ham_dir", "Dermoscopic"))
    pad_dir_name = os.path.basename(_settings.get("pad_dir", "Smartphone"))

    direction = st.radio(
        "Conversion Direction",
        [f"Dermoscopic → Smartphone  ({ham_dir_name} → {pad_dir_name})",
         f"Smartphone → Dermoscopic  ({pad_dir_name} → {ham_dir_name})"],
        horizontal=True,
        key="p7_direction",
    )
    reverse_mode = "Smartphone → Dermoscopic" in direction

    if reverse_mode:
        st.info(f"Converting **{pad_dir_name}** smartphone images → **{ham_dir_name}** dermoscopic style")
    else:
        st.info(f"Converting **{ham_dir_name}** dermoscopic images → **{pad_dir_name}** smartphone style")

    st.divider()

    # ── Step 1: Select disease ─────────────────────────────────────
    st.markdown("### Step 1 — Select Disease")

    _p7_dmap   = _settings.get("disease_map",   {})
    _p7_dnames = _settings.get("disease_names", {})

    if not _p7_dmap:
        st.error("Complete Step 2 — Disease Matching first.")
        st.stop()

    disease = st.selectbox(
        "Disease",
        list(_p7_dmap.keys()),
        format_func=lambda d: _p7_dnames.get(d, d.upper()),
        key="p7_disease",
    )
    disease_name = _p7_dnames.get(disease, disease.upper())

    params = load_params(disease)
    if params is None:
        st.error(f"Transformation parameters not found for {disease_name}. Run Phase 3 in Step 3 first.")
        st.stop()

    st.divider()

    # ── Step 2: How many images ─────────────────────────────────────
    st.markdown("### Step 2 — Number of Images")

    if reverse_mode:
        all_paths = load_pad_paths(disease, n=99999)
    else:
        all_paths = load_ham_paths(disease, n=99999)
    available = len(all_paths)

    c1, c2 = st.columns(2)
    src_label = pad_dir_name if reverse_mode else ham_dir_name
    c1.metric(f"{src_label} — {disease_name} Images Available", available)

    n_convert = c2.number_input(
        "Number of images to convert",
        min_value=1,
        max_value=available,
        value=min(5, available),
        step=1,
        key="p7_n",
    )

    st.divider()

    # ── Step 3: Conversion parameters summary ──────────────────────
    st.markdown("### Step 3 — Transformation Parameters")
    param_rows = []
    for feat in ["brightness_mean", "contrast_rms", "r_mean", "g_mean", "b_mean",
                 "sharpness_var_laplacian", "noise_variance"]:
        if feat in params:
            p = params[feat]
            param_rows.append({
                "Feature":    feat,
                "HAM Mean":   round(p.get("ham_mean", 0), 2),
                "PAD Mean":   round(p.get("pad_mean", 0), 2),
                "Shift":      round(p.get("shift", 0), 3),
                "Scale":      round(p.get("scale", 1), 3),
            })
    if param_rows:
        st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)

    st.divider()

    # ── Step 4: Output folder ──────────────────────────────────────
    st.markdown("### Step 4 — Output Folder")

    direction_folder = "smartphone_style" if not reverse_mode else "dermoscopic_style"
    default_out = os.path.join(_out_base(), "converted", direction_folder, disease_name)

    if "p7_outdir" not in st.session_state or st.session_state.get("p7_last_direction") != reverse_mode:
        st.session_state["p7_outdir"] = default_out
        st.session_state["p7_last_direction"] = reverse_mode

    col_browse, col_path = st.columns([1, 4])

    with col_browse:
        if st.button("📁 Browse Folder", key="p7_browse"):
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                root.wm_attributes("-topmost", True)
                chosen = filedialog.askdirectory(
                    title="Select output folder for converted images",
                    initialdir=st.session_state["p7_outdir"],
                )
                root.destroy()
                if chosen:
                    st.session_state["p7_outdir"] = chosen.replace("/", "\\")
            except Exception as e:
                st.error(f"Folder browser error: {e}")

    out_dir_input = col_path.text_input(
        "Output folder path",
        value=st.session_state["p7_outdir"],
        key="p7_outdir_text",
        label_visibility="collapsed",
    )
    st.session_state["p7_outdir"] = out_dir_input

    col_check, col_status = st.columns([1, 3])
    with col_check:
        if st.button("Verify Folder", key="p7_verify"):
            try:
                os.makedirs(out_dir_input, exist_ok=True)
                col_status.success(f"Folder ready: `{out_dir_input}`")
            except Exception as e:
                col_status.error(f"Cannot create folder: {e}")

    st.divider()

    # ── Convert button ─────────────────────────────────────────────
    st.markdown("### Step 5 — Convert")

    col_btn, col_reset = st.columns([1, 1])
    with col_btn:
        run = st.button("Convert Images", type="primary", use_container_width=True)
    with col_reset:
        if st.button("Reset / Convert New", use_container_width=True):
            for k in ["conv_result", "verify_result"]:
                st.session_state.pop(k, None)
            st.rerun()

    # Use cached conversion result if available
    if run:
        out_dir = out_dir_input.strip()
        if not out_dir:
            st.error("Please enter an output folder path.")
            st.stop()
        selected_paths = all_paths[:n_convert]
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            st.error(f"Cannot create output folder: {e}")
            st.stop()

        progress = st.progress(0, text="Starting conversion...")
        status   = st.empty()
        PREVIEW_N = 6          # only keep the first 6 in memory for preview
        preview_pairs = []     # list of (orig_path, out_path) for preview only

        for i, path in enumerate(selected_paths):
            rgb         = read_image(path)
            transformed = transform_image(rgb, params, reverse=reverse_mode)
            fname       = os.path.basename(path)
            out_path    = os.path.join(out_dir, os.path.splitext(fname)[0] + ".png")
            cv2.imwrite(out_path, cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR))

            # only store paths — NOT pixel arrays — to avoid RAM crash
            if i < PREVIEW_N:
                preview_pairs.append((path, out_path))

            # free memory immediately
            del rgb, transformed

            pct = int((i + 1) / n_convert * 100)
            progress.progress(pct, text=f"Converting {i+1} / {n_convert} images...")

        progress.progress(100, text="Done!")
        status.success(f"Converted {n_convert} {disease_name} images — saved to `{out_dir}`")

        # Cache conversion so re-runs don't repeat this
        st.session_state["conv_result"] = {
            "out_dir":        out_dir,
            "n_convert":      n_convert,
            "disease":        disease,
            "disease_name":   disease_name,
            "selected_paths": selected_paths,
            "preview_pairs":  preview_pairs,
        }

    # ── Restore from cache if button was not just clicked ─────────
    if "conv_result" in st.session_state and not run:
        _c = st.session_state["conv_result"]
        out_dir        = _c["out_dir"]
        n_convert      = _c["n_convert"]
        disease_name   = _c["disease_name"]
        selected_paths = _c["selected_paths"]
        preview_pairs  = _c["preview_pairs"]
        st.success(f"Converted {n_convert} {disease_name} images — saved to `{out_dir}`")

    if "conv_result" in st.session_state:
        st.divider()

        # ── Step 6: Show before / after (load from disk, not RAM) ──
        st.markdown("### Step 6 — HAM (Dermoscopic) → Smartphone-style")
        st.caption(f"Showing preview of {len(preview_pairs)} images (all {n_convert} saved to folder)")

        for idx, (orig_path, out_path) in enumerate(preview_pairs):
            fname    = os.path.splitext(os.path.basename(orig_path))[0]
            rgb_orig  = read_image(orig_path)
            rgb_trans = read_image(out_path)   # load converted PNG from disk

            st.markdown(f"""
<div style="background:#1a1d27;border:1px solid #2e3142;border-radius:10px;
            padding:16px 20px;margin-bottom:20px;">
  <div style="font-size:0.75rem;letter-spacing:0.1em;text-transform:uppercase;
              color:#6b7280;margin-bottom:12px;">Image {idx+1} — <b style="color:#e0e0e0;">{fname}</b></div>
</div>
""", unsafe_allow_html=True)

            col_orig, col_arrow, col_trans = st.columns([5, 1, 5])

            with col_orig:
                st.markdown(
                    '<div style="background:#0f1117;border:2px solid #3b82f6;border-radius:8px;'
                    'padding:8px;text-align:center;">'
                    '<div style="color:#3b82f6;font-size:0.7rem;font-weight:700;letter-spacing:0.1em;'
                    f'text-transform:uppercase;margin-bottom:6px;">{_dermo_name} — Dermoscopic</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.image(rgb_orig, use_container_width=True)
                del rgb_orig

            with col_arrow:
                st.markdown(
                    '<div style="text-align:center;padding-top:60px;'
                    'font-size:2rem;color:#10b981;">→</div>',
                    unsafe_allow_html=True,
                )

            with col_trans:
                st.markdown(
                    '<div style="background:#0f1117;border:2px solid #10b981;border-radius:8px;'
                    'padding:8px;text-align:center;">'
                    '<div style="color:#10b981;font-size:0.7rem;font-weight:700;letter-spacing:0.1em;'
                    'text-transform:uppercase;margin-bottom:6px;">Smartphone-style</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.image(rgb_trans, use_container_width=True)
                del rgb_trans

            st.divider()

        st.divider()

        # ── Step 7: Verify — each converted image vs all smartphone images
        from src.feature_extractor import extract_features
        from src.data_loader import load_pad_paths

        # In reverse mode compare against dermoscopic images, else smartphone images
        _exts = (".jpg", ".jpeg", ".png")
        if reverse_mode:
            _ref_dir = _settings.get("ham_dir", "")
            ref_dataset_name = ham_dir_name
        else:
            _ref_dir = _settings.get("pad_dir", "")
            ref_dataset_name = pad_dir_name

        if _ref_dir and os.path.exists(_ref_dir):
            ref_paths = [os.path.join(_ref_dir, f)
                         for f in os.listdir(_ref_dir) if f.lower().endswith(_exts)]
        else:
            ref_paths = load_pad_paths(disease, n=9999) if not reverse_mode else load_ham_paths(disease, n=9999)

        pad_paths = ref_paths
        n_pad = len(pad_paths)

        st.markdown(f"### Step 7 — Verify: Each Converted Image vs All {n_pad} {ref_dataset_name} Images")
        st.caption(
            f"For each of the {n_convert} converted images — compare against all {n_pad} "
            f"{ref_dataset_name} images, find the closest one, report closeness score."
        )

        VERIFY_FEATS = ["brightness_mean", "contrast_rms",
                        "r_mean", "g_mean", "b_mean",
                        "h_mean", "s_mean",
                        "sharpness_var_laplacian", "noise_variance"]

        _cached = (
            "verify_result" in st.session_state and
            st.session_state["verify_result"].get("disease") == disease and
            st.session_state["verify_result"].get("n_convert") == n_convert
        )

        if not _cached:
            verify_status = st.progress(0, text="Step 1/2 — Extracting features from PAD images...")

            # ── Extract PAD features once ──────────────────────────
            pad_feat_list = []
            pad_fnames    = []
            for i, fp in enumerate(pad_paths):
                feats = extract_features(read_image(fp))
                pad_feat_list.append({f: feats.get(f, 0.0) for f in VERIFY_FEATS})
                pad_fnames.append(os.path.splitext(os.path.basename(fp))[0])
                verify_status.progress(int((i+1)/n_pad*50),
                                       text=f"Step 1/2 — PAD features: {i+1}/{n_pad}")

            # Build PAD feature matrix (n_pad × n_feats)
            pad_matrix = np.array([[d[f] for f in VERIFY_FEATS] for d in pad_feat_list])

            # ── Extract converted features + find closest PAD ──────────
            conv_files = [
                os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + ".png")
                for p in selected_paths
            ]
            ham_fnames = [os.path.splitext(os.path.basename(p))[0] for p in selected_paths]

            rows = []
            for i, (conv_fp, orig_fp, ham_name) in enumerate(
                    zip(conv_files, selected_paths, ham_fnames)):

                verify_status.progress(50 + int((i+1)/n_convert*50),
                                       text=f"Step 2/2 — Comparing converted image {i+1}/{n_convert}...")

                if not os.path.exists(conv_fp):
                    continue

                # HAM original features
                ham_feats = extract_features(read_image(orig_fp))
                ham_vec   = np.array([ham_feats.get(f, 0.0) for f in VERIFY_FEATS])

                # Converted features
                conv_feats = extract_features(read_image(conv_fp))
                conv_vec   = np.array([conv_feats.get(f, 0.0) for f in VERIFY_FEATS])

                # Distance from converted to each PAD image (avg % deviation per feature)
                denom      = np.abs(pad_matrix) + 1e-9
                pct_diffs  = np.abs(pad_matrix - conv_vec) / denom * 100   # (n_pad × n_feats)
                distances  = pct_diffs.mean(axis=1)                         # (n_pad,)

                best_idx   = int(np.argmin(distances))
                best_dist  = float(distances[best_idx])
                closeness  = max(0.0, 100.0 - best_dist)
                status     = "_pending_"  # assigned after all scores computed

                row = {
                    "HAM Image":          ham_name,
                    "Closest PAD Image":  pad_fnames[best_idx],
                    "Closeness %":        round(closeness, 1),
                    "Status":             status,
                }
                # HAM original values
                for f in VERIFY_FEATS:
                    row[f"HAM_{f}"] = round(ham_feats.get(f, 0.0), 2)
                # Converted values
                for f in VERIFY_FEATS:
                    row[f"CONV_{f}"] = round(conv_feats.get(f, 0.0), 2)
                # Best PAD values
                for f, v in zip(VERIFY_FEATS, pad_matrix[best_idx]):
                    row[f"PAD_{f}"] = round(float(v), 2)

                rows.append(row)

            verify_status.empty()
            result_df = pd.DataFrame(rows)

            # Assign Close/Moderate/Far dynamically based on score distribution
            scores = result_df["Closeness %"].values
            high_thresh = float(np.percentile(scores, 67))  # top third = Close
            low_thresh  = float(np.percentile(scores, 33))  # bottom third = Far
            def _status(s):
                if s >= high_thresh: return "Close"
                if s >= low_thresh:  return "Moderate"
                return "Far"
            result_df["Status"] = result_df["Closeness %"].apply(_status)

            st.session_state["verify_result"] = {
                "result_df":  result_df,
                "pad_paths":  pad_paths,
                "pad_fnames": pad_fnames,
                "n_pad":      n_pad,
                "disease":    disease,
                "n_convert":  n_convert,
            }
        else:
            _v        = st.session_state["verify_result"]
            result_df = _v["result_df"]
            pad_paths = _v["pad_paths"]
            pad_fnames= _v["pad_fnames"]
            n_pad     = _v["n_pad"]

        close_n   = (result_df["Status"] == "Close").sum()
        mod_n     = (result_df["Status"] == "Moderate").sum()
        far_n     = (result_df["Status"] == "Far").sum()
        avg_score = result_df["Closeness %"].mean()

        # ── Summary explanation ────────────────────────────────────
        total_converted = len(result_df)
        _scores = result_df["Closeness %"].values
        _high_t = float(np.percentile(_scores, 67))
        _low_t  = float(np.percentile(_scores, 33))
        st.markdown(f"""
**What happened?**

You converted **{total_converted} dermoscopic {disease_name} images** into smartphone-style images using the learned statistical transformation.

Each converted image was compared against all **{n_pad} real {pad_dataset_name} images** to measure how visually similar it looks.

The {total_converted} images were ranked by similarity and split into three groups based on their actual scores:

- ✅ **Close ({close_n} images)** — Top group, score ≥ {_high_t:.0f}%. Most similar to real smartphone images. Safe to use for training.
- 🟡 **Moderate ({mod_n} images)** — Middle group, score {_low_t:.0f}–{_high_t:.0f}%. Acceptable for training.
- ❌ **Far ({far_n} images)** — Bottom group, score < {_low_t:.0f}%. Too different. Excluded from training.

**Average similarity: {avg_score:.1f}%**
""")
        st.divider()

        # ── Per-image table ────────────────────────────────────────
        st.markdown("#### Per-Image Closeness — All Converted Images")
        src_label_caption = pad_dir_name if reverse_mode else ham_dir_name
        tgt_label_caption = ham_dir_name if reverse_mode else pad_dir_name
        st.caption(f"Each row: {src_label_caption} original → Converted → Closest {tgt_label_caption} image found from {n_pad}")

        display_cols = (
            ["HAM Image", "Closest PAD Image", "Closeness %", "Status"] +
            [f"HAM_{f}" for f in ["brightness_mean","r_mean","h_mean"]] +
            [f"CONV_{f}" for f in ["brightness_mean","r_mean","h_mean"]] +
            [f"PAD_{f}"  for f in ["brightness_mean","r_mean","h_mean"]]
        )
        show_df = result_df[display_cols].rename(columns={
            "HAM_brightness_mean":  "HAM Bright",
            "HAM_r_mean":           "HAM R",
            "HAM_h_mean":           "HAM Hue",
            "CONV_brightness_mean": "CONV Bright",
            "CONV_r_mean":          "CONV R",
            "CONV_h_mean":          "CONV Hue",
            "PAD_brightness_mean":  "PAD Bright",
            "PAD_r_mean":           "PAD R",
            "PAD_h_mean":           "PAD Hue",
        })

        def colour_status(val):
            if val == "Close":    return "background-color:#14532d;color:#86efac"
            if val == "Moderate": return "background-color:#713f12;color:#fde68a"
            return "background-color:#7f1d1d;color:#fca5a5"

        def colour_score(val):
            if val >= 85: return "color:#86efac;font-weight:700"
            if val >= 65: return "color:#fde68a;font-weight:700"
            return "color:#fca5a5;font-weight:700"

        styled = (show_df.style
                  .applymap(colour_status, subset=["Status"])
                  .applymap(colour_score,  subset=["Closeness %"]))

        st.dataframe(styled, use_container_width=True, hide_index=True, height=420)

        # Download full results
        csv = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Results CSV",
            data=csv,
            file_name=f"{disease}_verification_results.csv",
            mime="text/csv",
        )

        st.divider()

        # ── Visual inspector — show converted + its closest PAD ────
        st.markdown("#### Visual Inspector — Converted Image vs Its Closest PAD Match")
        st.caption("Select any converted image to see it alongside the closest PAD smartphone image")

        img_names = result_df["HAM Image"].tolist()
        selected_img = st.selectbox("Select converted image", img_names, key="p7_inspect")

        if selected_img:
            sel_row   = result_df[result_df["HAM Image"] == selected_img].iloc[0]
            conv_fp_s = os.path.join(out_dir, selected_img + ".png")
            pad_fp_s  = pad_paths[pad_fnames.index(sel_row["Closest PAD Image"])]
            _ham_fnames = [os.path.splitext(os.path.basename(p))[0] for p in selected_paths]
            orig_fp_s = selected_paths[_ham_fnames.index(selected_img)]

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.markdown('<div style="border:2px solid #6b7280;border-radius:8px;padding:8px;">'
                            '<div style="color:#6b7280;font-size:0.7rem;font-weight:700;'
                            'text-transform:uppercase;margin-bottom:4px;">HAM — Original Dermoscopic</div>'
                            '</div>', unsafe_allow_html=True)
                st.image(read_image(orig_fp_s), use_container_width=True)
                st.caption(selected_img)

            with sc2:
                st.markdown('<div style="border:2px solid #3b82f6;border-radius:8px;padding:8px;">'
                            '<div style="color:#3b82f6;font-size:0.7rem;font-weight:700;'
                            'text-transform:uppercase;margin-bottom:4px;">Converted — Smartphone-style</div>'
                            '</div>', unsafe_allow_html=True)
                if os.path.exists(conv_fp_s):
                    st.image(read_image(conv_fp_s), use_container_width=True)
                score_col = "#86efac" if sel_row["Closeness %"] >= 85 else (
                            "#fde68a" if sel_row["Closeness %"] >= 65 else "#fca5a5")
                st.markdown(f'<div style="text-align:center;font-size:1.2rem;font-weight:700;'
                            f'color:{score_col};">Closeness: {sel_row["Closeness %"]}%</div>',
                            unsafe_allow_html=True)

            with sc3:
                st.markdown('<div style="border:2px solid #f97316;border-radius:8px;padding:8px;">'
                            '<div style="color:#f97316;font-size:0.7rem;font-weight:700;'
                            'text-transform:uppercase;margin-bottom:4px;">Closest PAD Smartphone Image</div>'
                            '</div>', unsafe_allow_html=True)
                st.image(read_image(pad_fp_s), use_container_width=True)
                st.caption(sel_row["Closest PAD Image"])

        # ── Step 8: Export for Training ────────────────────────────
        st.divider()
        st.markdown("### Step 8 — Export for Training")

        eligible   = result_df[result_df["Status"].isin(["Close", "Moderate"])]
        n_eligible = len(eligible)
        n_total_train = n_eligible + n_pad

        st.markdown(f"""
**What goes into the training set?**

Your goal is to train a classifier on smartphone-style images. You started with only **{n_pad} real smartphone images**.
By converting dermoscopic images that look close enough to smartphone style, you can expand the dataset.

| Source | Images | Why included |
|--------|--------|--------------|
| Real smartphone images | **{n_pad}** | Original {disease_name} images from your smartphone dataset |
| Converted — Close | **{close_n}** | Converted images that look ≥ 85% like real smartphone images |
| Converted — Moderate | **{mod_n}** | Converted images that look 65–85% like real smartphone images |
| **Total** | **{n_total_train}** | Combined training set ready for classification |

You now have **{n_total_train} smartphone-style {disease_name} images** instead of {n_pad} — that is **{n_total_train - n_pad} extra images** added by conversion.
""")

        # Output folder for training set
        ham_dir_name = os.path.basename(_settings.get("ham_dir", "dermoscopic"))
        pad_dir_name = os.path.basename(_settings.get("pad_dir", "smartphone"))
        default_export = os.path.join(_out_base(), "training_set", disease_name)

        if "p7_export_dir" not in st.session_state:
            st.session_state["p7_export_dir"] = default_export

        ecol1, ecol2 = st.columns([1, 4])
        with ecol1:
            if st.button("📁 Browse", key="p7_export_browse"):
                try:
                    import tkinter as tk
                    from tkinter import filedialog
                    root = tk.Tk(); root.withdraw()
                    root.wm_attributes("-topmost", True)
                    chosen = filedialog.askdirectory(
                        title="Select folder to save training images",
                        initialdir=st.session_state["p7_export_dir"],
                    )
                    root.destroy()
                    if chosen:
                        st.session_state["p7_export_dir"] = chosen.replace("/", "\\")
                except Exception as e:
                    st.error(f"Folder browser error: {e}")

        export_dir = ecol2.text_input(
            "Export folder path",
            value=st.session_state["p7_export_dir"],
            key="p7_export_dir_text",
            label_visibility="collapsed",
        )
        st.session_state["p7_export_dir"] = export_dir

        if reverse_mode:
            conv_folder_name = f"converted_{pad_dir_name}"
            real_folder_name = f"real_{ham_dir_name}"
        else:
            conv_folder_name = f"converted_{ham_dir_name}"
            real_folder_name = f"real_{pad_dir_name}"

        st.caption(
            f"Will create two subfolders: "
            f"`{export_dir}\\{conv_folder_name}\\` ({n_eligible} images) and "
            f"`{export_dir}\\{real_folder_name}\\` ({n_pad} images)"
        )

        if st.button("Export Training Set", type="primary", key="p7_export_btn"):
            import shutil

            conv_out = os.path.join(export_dir, conv_folder_name)
            pad_out  = os.path.join(export_dir, real_folder_name)
            os.makedirs(conv_out, exist_ok=True)
            os.makedirs(pad_out,  exist_ok=True)

            exp_prog = st.progress(0, text="Exporting converted images...")
            total    = n_eligible + n_pad
            done     = 0

            # Copy Close + Moderate converted images
            for _, row in eligible.iterrows():
                src = os.path.join(out_dir, row["HAM Image"] + ".png")
                dst = os.path.join(conv_out, row["HAM Image"] + ".png")
                if os.path.exists(src):
                    shutil.copy2(src, dst)
                done += 1
                exp_prog.progress(int(done / total * 100),
                                  text=f"Converted images: {done}/{n_eligible}")

            # Copy real PAD images
            for i, fp in enumerate(pad_paths):
                fname = os.path.basename(fp)
                shutil.copy2(fp, os.path.join(pad_out, fname))
                done += 1
                exp_prog.progress(int(done / total * 100),
                                  text=f"PAD images: {i+1}/{n_pad}")

            exp_prog.progress(100, text="Done!")
            st.success(f"""
Training set exported successfully!
- Converted (Close + Moderate): **{n_eligible} images** → `{conv_out}`
- Real {ref_dataset_name}: **{n_pad} images** → `{pad_out}`
- **Total: {n_total_train} smartphone-style {disease_name} images**
            """)

        # ── Final summary ──────────────────────────────────────────
        st.divider()
        st.markdown("### Summary")
        st.markdown(f"""
```
Input    : {n_convert} Dermoscopic {disease_name} Images
                 |
                 v
   Disease-specific Statistical Transformation
   (Brightness · Contrast · Colour · Sharpness · Noise)
                 |
                 v
Output   : {n_convert} Smartphone-style {disease_name} Images
Saved    : {out_dir}

Verification vs {n_pad} {ref_dataset_name} Images (nearest-neighbour):
  Avg Closeness Score : {avg_score:.1f}%
  Close  (>= 85%)     : {close_n} images
  Moderate (65-85%)   : {mod_n}  images
  Far    (<  65%)     : {far_n}  images

Training Set Export:
  Real PAD images      : {n_pad}
  Converted (Close+Mod): {n_eligible}
  Total                : {n_total_train} images  ({n_total_train // n_pad}x increase)
```
        """)
