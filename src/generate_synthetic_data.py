"""
generate_synthetic_data.py
===========================
Programmatically generate realistic 2D mock "microplastic particle" micrographs
for two states:

    * BEFORE degradation : larger, smoother-edged, mostly solid particles.
    * AFTER  degradation : smaller, rougher/irregular edges, more internal
                           pores and cracks, some hollow interiors.

These states mimic the qualitative observations reported for photocatalytically
degraded micro/nanoplastics (sharp fragmentation for PE-like particles, smoother
shapes with hollow interiors for PS-like particles) so that the downstream
segmentation + morphometrics pipeline has something meaningful to quantify.

Each particle is built from a random Fourier boundary r(theta), rasterized to a
polygon, given internal texture + pores, composited onto a light background, and
finally corrupted with electron-micrograph-style noise (Gaussian + Poisson/shot
+ speckle + a smooth illumination gradient).

Usage
-----
    python src/generate_synthetic_data.py --out data/synthetic --n-before 20 \
        --n-after 20 --size 1024 --seed 42 --save-masks

Outputs
-------
    <out>/before/img_0000.png ...
    <out>/after/img_0000.png ...
    <out>/before_masks/img_0000.png ...   (if --save-masks; instance labels)
    <out>/after_masks/img_0000.png ...
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass

import numpy as np
from skimage.draw import polygon as sk_polygon, disk as sk_disk
from skimage.io import imsave
from skimage.filters import gaussian
from tqdm import tqdm

# Canonical seed. Every stochastic step in this repo derives from it so that
# each execution reproduces identical images, metrics, and figures.
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Pin every RNG that any dependency might touch (belt-and-suspenders).

    The generation itself is driven by an explicit ``numpy`` Generator seeded
    with the same value; these global seeds additionally cover Python's
    ``random`` and any library that reaches for the legacy global ``numpy``
    state or hash randomization.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Configuration for the two degradation states.
# --------------------------------------------------------------------------- #
@dataclass
class StateConfig:
    """Controls how particles look for a given degradation state."""
    name: str
    radius_range: tuple[float, float]      # particle radius in px
    roughness: float                        # amplitude of high-freq boundary harmonics
    n_harmonics: int                        # how many boundary harmonics
    pore_density: float                     # expected pores per particle
    pore_radius_frac: tuple[float, float]   # pore radius as fraction of particle radius
    hollow_prob: float                      # chance a particle has a hollow interior
    particles_per_image: tuple[int, int]    # min/max particle count


BEFORE = StateConfig(
    name="before",
    radius_range=(45, 90),
    roughness=0.06,
    n_harmonics=4,
    pore_density=0.4,
    pore_radius_frac=(0.05, 0.12),
    hollow_prob=0.05,
    particles_per_image=(6, 12),
)

AFTER = StateConfig(
    name="after",
    radius_range=(20, 55),
    roughness=0.22,
    n_harmonics=9,
    pore_density=3.0,
    pore_radius_frac=(0.06, 0.20),
    hollow_prob=0.45,
    particles_per_image=(10, 20),
)


# --------------------------------------------------------------------------- #
# Particle geometry
# --------------------------------------------------------------------------- #
def _boundary_polygon(cy: float, cx: float, radius: float, cfg: StateConfig,
                      rng: np.random.Generator, n_points: int = 240):
    """Return (rr, cc) polygon vertices for one deformed-blob particle.

    The boundary is r(theta) = radius * (1 + sum_k a_k cos(k*theta + phi_k)).
    Higher `roughness` / more harmonics => more irregular, degraded-looking edges.
    """
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    r = np.ones_like(theta)
    for k in range(2, cfg.n_harmonics + 2):
        amp = cfg.roughness * rng.uniform(0.4, 1.0) / (k ** 0.5)
        phi = rng.uniform(0, 2 * np.pi)
        r += amp * np.cos(k * theta + phi)
    r = np.clip(r, 0.35, 1.8) * radius
    yy = cy + r * np.sin(theta)
    xx = cx + r * np.cos(theta)
    return yy, xx


def _add_particle(canvas: np.ndarray, label_map: np.ndarray, label_id: int,
                  cfg: StateConfig, rng: np.random.Generator) -> bool:
    """Rasterize a single particle onto `canvas` (float 0..1) and `label_map`.

    Returns True on success, False if the particle could not be placed without
    excessive overlap (so the caller can retry).
    """
    h, w = canvas.shape
    radius = rng.uniform(*cfg.radius_range)
    margin = int(radius * 1.9)
    if margin * 2 >= min(h, w):
        return False
    cy = rng.uniform(margin, h - margin)
    cx = rng.uniform(margin, w - margin)

    yy, xx = _boundary_polygon(cy, cx, radius, cfg, rng)
    rr, cc = sk_polygon(yy, xx, shape=canvas.shape)
    if rr.size == 0:
        return False

    # Reject if it would heavily overlap an existing particle (keep some touching).
    occupied = label_map[rr, cc] > 0
    if occupied.mean() > 0.25:
        return False

    # Base particle intensity (darker than the light background, TEM-like).
    base = rng.uniform(0.42, 0.60)
    # Subtle internal texture so roughness metrics have signal to work with.
    texture = gaussian(rng.normal(0, 1, canvas.shape), sigma=2.0)
    tex_local = 0.05 * texture[rr, cc]
    canvas[rr, cc] = np.clip(base + tex_local, 0.05, 0.95)
    label_map[rr, cc] = label_id

    # Hollow interior (characteristic of degraded PS-like particles).
    if rng.random() < cfg.hollow_prob:
        hr = radius * rng.uniform(0.30, 0.55)
        hrr, hcc = sk_disk((cy, cx), hr, shape=canvas.shape)
        # Only hollow-out pixels that belong to this particle.
        keep = label_map[hrr, hcc] == label_id
        canvas[hrr[keep], hcc[keep]] = rng.uniform(0.80, 0.92)

    # Internal pores / voids. In TEM, voids transmit more electrons and so
    # appear BRIGHT (close to background), which is also what lets the
    # morphometrics stage measure them as porosity.
    n_pores = rng.poisson(cfg.pore_density)
    for _ in range(n_pores):
        pr = radius * rng.uniform(*cfg.pore_radius_frac)
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0, radius * 0.6)
        py = cy + dist * np.sin(ang)
        px = cx + dist * np.cos(ang)
        prr, pcc = sk_disk((py, px), pr, shape=canvas.shape)
        keep = label_map[prr, pcc] == label_id
        canvas[prr[keep], pcc[keep]] = rng.uniform(0.82, 0.93)

    return True


# --------------------------------------------------------------------------- #
# Noise model (electron-micrograph flavour)
# --------------------------------------------------------------------------- #
def _apply_micrograph_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add smooth illumination gradient + Poisson shot + Gaussian + speckle noise."""
    h, w = img.shape

    # Smooth, low-frequency illumination gradient (uneven detector response).
    gy = np.linspace(rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), h)[:, None]
    gx = np.linspace(rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), w)[None, :]
    img = img + gy + gx

    # Poisson / shot noise (scaled so it is visible but not destructive).
    scale = 900.0
    img = rng.poisson(np.clip(img, 0, 1) * scale) / scale

    # Speckle (multiplicative) + additive Gaussian read noise.
    img = img * (1.0 + rng.normal(0, 0.04, img.shape))
    img = img + rng.normal(0, 0.03, img.shape)

    # Mild blur to emulate finite point-spread / defocus.
    img = gaussian(img, sigma=0.7)
    return np.clip(img, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Image + dataset generation
# --------------------------------------------------------------------------- #
def generate_image(cfg: StateConfig, size: int, rng: np.random.Generator):
    """Return (image_uint8, label_map_uint16) for one synthetic micrograph."""
    background = rng.uniform(0.86, 0.94)
    canvas = np.full((size, size), background, dtype=np.float64)
    label_map = np.zeros((size, size), dtype=np.uint16)

    n_target = rng.integers(*cfg.particles_per_image)
    placed, attempts, label_id = 0, 0, 1
    while placed < n_target and attempts < n_target * 12:
        attempts += 1
        if _add_particle(canvas, label_map, label_id, cfg, rng):
            placed += 1
            label_id += 1

    noisy = _apply_micrograph_noise(canvas, rng)
    img_u8 = (noisy * 255).astype(np.uint8)
    return img_u8, label_map


def generate_dataset(out_dir: str, cfg: StateConfig, n_images: int, size: int,
                     rng: np.random.Generator, save_masks: bool) -> None:
    img_dir = os.path.join(out_dir, cfg.name)
    os.makedirs(img_dir, exist_ok=True)
    if save_masks:
        mask_dir = os.path.join(out_dir, f"{cfg.name}_masks")
        os.makedirs(mask_dir, exist_ok=True)

    for i in tqdm(range(n_images), desc=f"generating {cfg.name}"):
        img, labels = generate_image(cfg, size, rng)
        imsave(os.path.join(img_dir, f"img_{i:04d}.png"), img, check_contrast=False)
        if save_masks:
            imsave(os.path.join(mask_dir, f"img_{i:04d}.png"), labels,
                   check_contrast=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic microplastic micrographs.")
    p.add_argument("--out", default="data/synthetic", help="output root directory")
    p.add_argument("--n-before", type=int, default=20)
    p.add_argument("--n-after", type=int, default=20)
    p.add_argument("--size", type=int, default=1024, help="image side length in px")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--save-masks", action="store_true",
                   help="also save ground-truth instance-label masks")
    args = p.parse_args()

    # Pin all global RNGs, then drive generation from an explicit seeded Generator.
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    generate_dataset(args.out, BEFORE, args.n_before, args.size, rng, args.save_masks)
    generate_dataset(args.out, AFTER, args.n_after, args.size, rng, args.save_masks)
    print(f"\nDone. Images written under: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
