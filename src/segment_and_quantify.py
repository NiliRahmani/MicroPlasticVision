"""
segment_and_quantify.py
=======================
Segment microplastic particles from a micrograph and compute per-particle
morphometrics.

Pipeline (classical, dependency-light, runs on CPU in the browser or Colab):

    1. Read grayscale image.
    2. Denoise (median + Gaussian) -- treat the image as a 2D signal.
    3. Otsu threshold (auto-oriented so particles = foreground).
    4. Morphological clean-up + fill holes for the particle body.
    5. Watershed on the distance transform to split touching particles.
    6. regionprops + custom metrics per particle.

Metrics per particle
---------------------
    * area_px                 : filled area in pixels
    * equivalent_diameter_px  : diameter of a circle with the same area
    * feret_max_px            : maximum caliper (Feret) diameter
    * feret_min_px            : minimum caliper diameter
    * circularity             : 4*pi*Area / Perimeter^2   (1.0 = perfect circle)
    * solidity                : Area / ConvexArea         (convexity measure)
    * porosity                : fraction of the particle body occupied by voids
    * roughness_fft           : high-frequency energy ratio of the radial boundary
                                signature  <-- EE / signal-processing angle
    * roughness_grad          : mean internal gradient magnitude (surface texture)

The FFT roughness treats the particle outline as a 1-D periodic signal r(theta),
takes its Fourier transform, and reports the fraction of spectral energy carried
by the high-frequency harmonics -- a smooth blob is low, a jagged/degraded edge
is high.

Usage
-----
    # quantify one image
    python src/segment_and_quantify.py --image data/synthetic/after/img_0000.png \
        --out results/after_metrics.csv --overlay results/after_overlay.png

    # quantify every image in a folder and tag them with a state label
    python src/segment_and_quantify.py --folder data/synthetic/before \
        --state before --out results/before_metrics.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import random

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.color import label2rgb
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.io import imread, imsave
from skimage.measure import regionprops, label as sk_label, find_contours
from skimage.morphology import (remove_small_objects, remove_small_holes,
                                binary_opening, disk)
from skimage.segmentation import watershed, clear_border

# Canonical seed shared across the repo. Segmentation and morphometrics are
# deterministic (Otsu, watershed, and regionprops carry no RNG), but we pin the
# global RNGs anyway so every run is bit-for-bit reproducible even if a
# dependency ever reaches for the global numpy / random state.
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Pin Python, NumPy, and hash-seed RNGs for fully reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def segment_particles(gray: np.ndarray, min_area: int = 150,
                      split_touching: bool = True) -> np.ndarray:
    """Return an integer label image (0 = background, 1..N = particles).

    `gray` is a uint8 or float grayscale image. Particles are assumed to be the
    minority/darker OR brighter class; orientation is decided automatically.
    """
    g = gray.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-8)

    # --- denoise: median kills speckle, Gaussian smooths read noise ---------- #
    g_u8 = (g * 255).astype(np.uint8)
    g_u8 = cv2.medianBlur(g_u8, 5)
    g_u8 = cv2.GaussianBlur(g_u8, (5, 5), 0)

    # --- threshold (auto orientation) ---------------------------------------- #
    thr = threshold_otsu(g_u8)
    fg_dark = g_u8 < thr
    fg_bright = g_u8 > thr
    # Particles are whichever class is the minority (typical for micrographs).
    mask = fg_dark if fg_dark.mean() <= fg_bright.mean() else fg_bright

    # --- clean up ------------------------------------------------------------ #
    mask = binary_opening(mask, disk(2))
    mask = remove_small_holes(mask, area_threshold=min_area)
    mask = remove_small_objects(mask, min_size=min_area)
    mask = clear_border(mask)  # drop particles cut off by the frame

    if mask.sum() == 0:
        return np.zeros_like(gray, dtype=np.int32)

    if not split_touching:
        return sk_label(mask).astype(np.int32)

    # --- watershed to separate touching particles ---------------------------- #
    # Smooth the distance transform before seeding: a rough/degraded particle
    # boundary produces many spurious local maxima, which would over-segment one
    # particle into several. Blurring collapses those into one seed per particle.
    distance = ndi.distance_transform_edt(mask)
    distance_smooth = ndi.gaussian_filter(distance, sigma=3)

    # Seed spacing scales with particle size so we don't shatter small fragments.
    min_dist = max(12, int(0.6 * np.sqrt(min_area / np.pi)))
    coords = peak_local_max(distance_smooth, min_distance=min_dist, labels=mask,
                            exclude_border=False)
    markers = np.zeros(distance.shape, dtype=np.int32)
    if coords.size:
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    markers, _ = ndi.label(markers > 0)
    if markers.max() == 0:                       # fallback: no clear peaks
        return sk_label(mask).astype(np.int32)
    labels = watershed(-distance_smooth, markers, mask=mask)
    return labels.astype(np.int32)


# --------------------------------------------------------------------------- #
# Morphometrics
# --------------------------------------------------------------------------- #
def _feret_diameters(coords_rc: np.ndarray) -> tuple[float, float]:
    """Max and min caliper (Feret) diameters from a particle's pixel coords."""
    if len(coords_rc) < 3:
        return 0.0, 0.0
    pts = coords_rc[:, ::-1].astype(np.float32)  # (x, y) for cv2
    hull = cv2.convexHull(pts)
    hull = hull.reshape(-1, 2)
    # Max Feret: largest pairwise distance across hull vertices.
    d = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=-1)
    feret_max = float(d.max()) if d.size else 0.0
    # Min Feret: smallest width via rotating-calipers approximation over hull edges.
    feret_min = feret_max
    n = len(hull)
    for i in range(n):
        p1, p2 = hull[i], hull[(i + 1) % n]
        edge = p2 - p1
        norm = np.linalg.norm(edge)
        if norm < 1e-6:
            continue
        normal = np.array([-edge[1], edge[0]]) / norm
        proj = (hull - p1) @ normal
        width = proj.max() - proj.min()
        feret_min = min(feret_min, float(width))
    return feret_max, feret_min


def roughness_fft(mask: np.ndarray, n_samples: int = 256,
                  high_freq_cut: int = 6) -> float:
    """Boundary-signature roughness via FFT (the EE/signal-processing metric).

    Extract the particle outline, convert it to a radial signature r(theta)
    sampled uniformly in angle, take the FFT, and return the fraction of spectral
    energy above `high_freq_cut` harmonics (ignoring the DC/size term). Smooth
    particles -> ~0; jagged, degraded edges -> larger.
    """
    contours = find_contours(mask.astype(float), 0.5)
    if not contours:
        return 0.0
    contour = max(contours, key=len)  # (row, col)
    cy, cx = contour[:, 0].mean(), contour[:, 1].mean()
    dy, dx = contour[:, 0] - cy, contour[:, 1] - cx
    theta = np.arctan2(dy, dx)
    r = np.hypot(dy, dx)

    # Resample r onto a uniform theta grid so the FFT is well defined.
    order = np.argsort(theta)
    theta_s, r_s = theta[order], r[order]
    grid = np.linspace(-np.pi, np.pi, n_samples, endpoint=False)
    r_uniform = np.interp(grid, theta_s, r_s, period=2 * np.pi)

    spectrum = np.abs(np.fft.rfft(r_uniform - r_uniform.mean())) ** 2
    total = spectrum.sum()
    if total < 1e-12:
        return 0.0
    high = spectrum[high_freq_cut:].sum()
    return float(high / total)


def roughness_gradient(region_intensity: np.ndarray, region_mask: np.ndarray) -> float:
    """Mean internal gradient magnitude -- a texture/surface-roughness proxy."""
    if region_intensity.size == 0 or region_mask.sum() == 0:
        return 0.0
    gy, gx = np.gradient(region_intensity.astype(np.float32))
    grad = np.hypot(gy, gx)
    return float(grad[region_mask].mean())


def quantify(labels: np.ndarray, gray: np.ndarray,
             pixel_size_um: float | None = None) -> pd.DataFrame:
    """Compute the per-particle metric table for a labeled image."""
    g = gray.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-8)
    rows = []

    for prop in regionprops(labels, intensity_image=g):
        filled = prop.image_filled
        body_area = float(filled.sum())
        if body_area <= 0:
            continue

        # Porosity: fraction of the (hole-filled) particle body whose intensity
        # is void-like, i.e. much brighter than the surrounding solid material.
        # Threshold is set per-particle from its own solid intensity so it is
        # robust to overall brightness. This is independent of any hole-filling
        # done during segmentation, so voids are still measured.
        body_intensity = prop.image_intensity[filled]
        if body_intensity.size:
            solid_level = np.median(body_intensity[body_intensity < np.quantile(
                body_intensity, 0.7)]) if body_intensity.size > 5 else body_intensity.min()
            void_thresh = solid_level + 0.30      # voids sit well above solid level
            porosity = float((body_intensity > void_thresh).mean())
        else:
            porosity = 0.0

        perim = float(prop.perimeter) if prop.perimeter else 0.0
        circularity = (4 * np.pi * body_area / (perim ** 2)) if perim > 0 else 0.0
        circularity = min(circularity, 1.0)

        feret_max, feret_min = _feret_diameters(prop.coords)
        r_fft = roughness_fft(filled)
        r_grad = roughness_gradient(prop.image_intensity, prop.image)

        rows.append({
            "label": int(prop.label),
            "area_px": body_area,
            "equivalent_diameter_px": float(prop.equivalent_diameter),
            "feret_max_px": feret_max,
            "feret_min_px": feret_min,
            "aspect_ratio": (feret_max / feret_min) if feret_min > 0 else np.nan,
            "circularity": circularity,
            "solidity": float(prop.solidity),
            "porosity": porosity,
            "roughness_fft": r_fft,
            "roughness_grad": r_grad,
            "centroid_y": float(prop.centroid[0]),
            "centroid_x": float(prop.centroid[1]),
        })

    df = pd.DataFrame(rows)
    if pixel_size_um and not df.empty:
        df["equivalent_diameter_um"] = df["equivalent_diameter_px"] * pixel_size_um
        df["feret_max_um"] = df["feret_max_px"] * pixel_size_um
        df["area_um2"] = df["area_px"] * (pixel_size_um ** 2)
    return df


# --------------------------------------------------------------------------- #
# Overlay for visual QC / the Streamlit app
# --------------------------------------------------------------------------- #
def make_overlay(gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return an RGB uint8 overlay of colored segments + outlines on the image."""
    g = gray.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-8)
    rgb = label2rgb(labels, image=g, bg_label=0, alpha=0.35, image_alpha=1.0)
    rgb = (rgb * 255).astype(np.uint8)
    # Draw crisp white contours for each particle.
    for prop in regionprops(labels):
        for contour in find_contours(prop.image_filled.astype(float), 0.5):
            contour = contour + np.array([prop.bbox[0], prop.bbox[1]])
            pts = np.fliplr(contour).astype(np.int32)
            cv2.polylines(rgb, [pts], isClosed=True, color=(255, 255, 255),
                          thickness=1)
    return rgb


def analyze_image(path_or_array, pixel_size_um: float | None = None,
                  min_area: int = 150):
    """Convenience wrapper: image -> (labels, metrics_df, overlay_rgb)."""
    if isinstance(path_or_array, str):
        gray = imread(path_or_array, as_gray=True)
    else:
        gray = path_or_array
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    if gray.dtype != np.uint8 and gray.max() <= 1.0:
        gray = (gray * 255).astype(np.uint8)

    labels = segment_particles(gray, min_area=min_area)
    df = quantify(labels, gray, pixel_size_um=pixel_size_um)
    overlay = make_overlay(gray, labels)
    return labels, df, overlay


# --------------------------------------------------------------------------- #
# ---  ZERO-SHOT DEEP-LEARNING HOOK (SAM / U-Net) -- stubbed on purpose  ------ #
# --------------------------------------------------------------------------- #
def segment_particles_sam(gray: np.ndarray, checkpoint: str | None = None):
    """Drop-in slot for a zero-shot SAM / SAM2 segmentation backend.

    The classical `segment_particles` above needs no training and runs anywhere,
    which is ideal for a portable demo. For production on Prof. Zhao's real
    TEM/SEM stacks, swap in Segment Anything (or a fine-tuned U-Net / Cellpose)
    here -- the rest of the pipeline (quantify / overlay / evaluate) is unchanged
    because it only depends on the returned integer label image.

    Reference implementation (uncomment after `pip install segment-anything`):

        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint)
        generator = SamAutomaticMaskGenerator(sam)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        masks = generator.generate(rgb)
        labels = np.zeros(gray.shape, dtype=np.int32)
        for i, m in enumerate(sorted(masks, key=lambda x: -x["area"]), start=1):
            labels[m["segmentation"]] = i
        return labels
    """
    raise NotImplementedError(
        "SAM backend is a stub. Install `segment-anything`, download a checkpoint, "
        "and uncomment the reference implementation in this function.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Segment + quantify microplastic particles.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="path to a single micrograph")
    src.add_argument("--folder", help="folder of micrographs (*.png/*.tif/*.jpg)")
    p.add_argument("--state", default=None,
                   help="optional label (e.g. before/after) added as a column")
    p.add_argument("--out", default="results/metrics.csv", help="output CSV path")
    p.add_argument("--overlay", default=None,
                   help="save a segmentation overlay PNG (single-image mode only)")
    p.add_argument("--pixel-size-um", type=float, default=None,
                   help="microns per pixel, to report physical units")
    p.add_argument("--min-area", type=int, default=150)
    p.add_argument("--seed", type=int, default=SEED,
                   help="global RNG seed for fully reproducible runs")
    args = p.parse_args()

    set_global_seed(args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if args.image:
        paths = [args.image]
    else:
        exts = ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg")
        paths = sorted(sum([glob.glob(os.path.join(args.folder, e)) for e in exts], []))
    if not paths:
        raise SystemExit("No images found.")

    all_df = []
    for path in paths:
        labels, df, overlay = analyze_image(path, pixel_size_um=args.pixel_size_um,
                                            min_area=args.min_area)
        df.insert(0, "image", os.path.basename(path))
        if args.state:
            df.insert(1, "state", args.state)
        all_df.append(df)
        print(f"{os.path.basename(path)}: {len(df)} particles")
        if args.overlay and args.image:
            os.makedirs(os.path.dirname(args.overlay) or ".", exist_ok=True)
            imsave(args.overlay, overlay, check_contrast=False)

    result = pd.concat(all_df, ignore_index=True) if all_df else pd.DataFrame()
    result.to_csv(args.out, index=False)
    print(f"\nWrote {len(result)} particle rows -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
