"""
MicroPlastic-Vision -- Streamlit dashboard
==========================================
Upload one or more micrographs (single image or a "stack"). The app segments the
microplastic particles, overlays the result, computes per-particle morphometrics,
and -- if you tag images as `before` / `after` -- draws a live degradation
comparison. Everything runs on CPU in the browser; no lab data required.

Run
---
    pip install -r requirements.txt
    streamlit run app/app.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Make src/ importable whether launched from repo root or elsewhere.
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from segment_and_quantify import analyze_image, set_global_seed  # noqa: E402

set_global_seed()  # reproducible results across sessions
sns.set_theme(style="whitegrid")
PALETTE = {"before": "#4C72B0", "after": "#C44E52"}

st.set_page_config(page_title="MicroPlastic-Vision", page_icon="🔬", layout="wide")


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
st.sidebar.title("🔬 MicroPlastic-Vision")
st.sidebar.caption("Automated segmentation & morphometrics for microplastic "
                   "micrographs.")
min_area = st.sidebar.slider("Min particle area (px)", 50, 1000, 150, step=25,
                             help="Smaller = detect finer fragments (more noise).")
pixel_size = st.sidebar.number_input(
    "Pixel size (µm/px, optional)", min_value=0.0, value=0.0, step=0.01,
    help="Set >0 to report physical units. Leave 0 to stay in pixels.")
pixel_size = pixel_size or None
state_tag = st.sidebar.selectbox(
    "Tag these images as", ["(none)", "before", "after"],
    help="Tag uploads to build a before/after degradation comparison.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Backend:** classical CV (Otsu + watershed).\n\n"
    "Swap in zero-shot **SAM** or a fine-tuned **U-Net** via "
    "`segment_particles_sam()` for production on real TEM/SEM stacks.")


# --------------------------------------------------------------------------- #
# Session store so before/after accumulate across uploads
# --------------------------------------------------------------------------- #
if "particles" not in st.session_state:
    st.session_state["particles"] = pd.DataFrame()


def _reset():
    st.session_state["particles"] = pd.DataFrame()


st.title("Automated Microplastic Quantification")
st.markdown(
    "Turn qualitative *'it looks more degraded'* into **reproducible numbers**: "
    "particle size, circularity, edge roughness (FFT), and porosity — segmented "
    "and measured automatically.")

col_u, col_r = st.columns([4, 1])
with col_u:
    uploads = st.file_uploader(
        "Upload micrograph(s) — PNG / TIFF / JPG (an image 'stack' = multiple files)",
        type=["png", "tif", "tiff", "jpg", "jpeg"], accept_multiple_files=True)
with col_r:
    st.write("")
    st.write("")
    st.button("Clear session", on_click=_reset, use_container_width=True)


# --------------------------------------------------------------------------- #
# Process uploads
# --------------------------------------------------------------------------- #
if uploads:
    per_image_rows = []
    for up in uploads:
        img = np.array(Image.open(up).convert("L"))
        labels, df, overlay = analyze_image(img, pixel_size_um=pixel_size,
                                            min_area=min_area)

        st.subheader(f"📄 {up.name} — {len(df)} particles detected")
        c1, c2 = st.columns(2)
        with c1:
            st.image(img, caption="Input micrograph", use_container_width=True,
                     clamp=True)
        with c2:
            st.image(overlay, caption="Segmentation overlay",
                     use_container_width=True)

        if not df.empty:
            show_cols = [c for c in [
                "label", "equivalent_diameter_px", "feret_max_px", "circularity",
                "roughness_fft", "porosity", "solidity"] if c in df.columns]
            st.dataframe(df[show_cols].round(3), use_container_width=True,
                         height=240)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Particles", len(df))
            m2.metric("Median diameter (px)",
                      f"{df['equivalent_diameter_px'].median():.1f}")
            m3.metric("Mean circularity", f"{df['circularity'].mean():.2f}")
            m4.metric("Mean roughness (FFT)", f"{df['roughness_fft'].mean():.3f}")

            df.insert(0, "image", up.name)
            if state_tag != "(none)":
                df.insert(1, "state", state_tag)
            per_image_rows.append(df)
        st.markdown("---")

    if per_image_rows:
        new = pd.concat(per_image_rows, ignore_index=True)
        st.session_state["particles"] = pd.concat(
            [st.session_state["particles"], new], ignore_index=True)


# --------------------------------------------------------------------------- #
# Aggregate + before/after comparison
# --------------------------------------------------------------------------- #
data = st.session_state["particles"]
if not data.empty:
    st.header("📊 Session aggregate")
    st.download_button("⬇️ Download all particle metrics (CSV)",
                       data.to_csv(index=False).encode("utf-8"),
                       file_name="microplastic_metrics.csv", mime="text/csv")

    if "state" in data.columns and set(data["state"].dropna()) >= {"before", "after"}:
        st.subheader("Before vs. after degradation")
        metrics = [("equivalent_diameter_px", "Equivalent diameter (px)"),
                   ("circularity", "Circularity"),
                   ("roughness_fft", "Edge roughness (FFT)"),
                   ("porosity", "Porosity")]
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, (col, label) in zip(axes.ravel(), metrics):
            for state in ("before", "after"):
                sub = data.loc[data["state"] == state, col].dropna()
                if sub.empty:
                    continue
                sns.histplot(sub, ax=ax, stat="density", bins=20, kde=True,
                             color=PALETTE[state], alpha=0.45, label=state,
                             edgecolor="none")
                ax.axvline(sub.mean(), color=PALETTE[state], ls="--", lw=2)
            ax.set_title(label, weight="bold")
            ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig)
    elif state_tag != "(none)":
        st.info("Tag some images as **before** and others as **after** "
                "(sidebar) to unlock the live degradation comparison.")
else:
    st.info("👆 Upload micrographs to begin. No data handy? Generate synthetic "
            "ones:  `python src/generate_synthetic_data.py --save-masks`")
