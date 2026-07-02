<h1 align="center">🔬 MicroPlastic-Vision</h1>

<p align="center">
  <b>An automated AI + signal-processing layer that turns microplastic micrographs into publication-grade numbers.</b><br>
  <i>Zero bench space. Zero wet-lab onboarding. Plug-and-play with your existing imaging workflow.</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/backend-classical%20CV%20%2B%20SAM%2FU--Net%20ready-1F3A5F">
  <img src="https://img.shields.io/badge/runs%20on-CPU%20%7C%20Colab%20%7C%20browser-2E7D6E">
  <img src="https://img.shields.io/badge/data-synthetic%20%2F%20bring%20your%20own-C44E52">
  <img src="https://img.shields.io/badge/license-MIT-black">
</p>

---

## The bottleneck this removes

Recent electron-tomography work on photocatalytically degraded micro- and nanoplastics (Zhao & Anderson, *Nanotechnology*, 2024) characterizes degradation **by eye** — "sharp breaks vs. smooth shapes," visually inspecting pores and hollow interiors, hand-measuring a handful of particles. That manual step is a **throughput bottleneck**: it is slow, hard to reproduce between students, and does not scale to the hundreds of particles in a single frame.

**MicroPlastic-Vision replaces that manual step with an automated computational layer.** Your team runs the experiments and exports images; the pipeline returns segmented, sized, and characterized particle populations — plus a ready-to-publish before/after degradation figure — in seconds.

| Manual workflow today | With MicroPlastic-Vision |
|---|---|
| "It *looks* more degraded" | Objective distributions: size, circularity, roughness, porosity |
| A few particles hand-measured | Hundreds of particles per image, automatically |
| Irreproducible between students | Deterministic, scripted, version-controlled CSVs |
| Qualitative figures | Publication-grade before/after comparison figures |
| Needs a person at the microscope + bench | Runs on a laptop/Colab — **no bench, no lab access** |

---

## 📈 The ROI: what an AI/Data collaborator adds

This project is a working demonstration of a **plug-and-play computational layer** for an experimental lab, delivered by a collaborator whose background is a deliberate two-in-one fit:

- **⚡ Layer 1 — Electrical Engineering / Signal Processing (raw-data handling).** Noisy micrographs, force curves, and sensor logs are just signals. Denoising, FFT-based feature extraction, and preprocessing are native skills — *your students don't have to become data engineers.*
- **🧠 Layer 2 — Applied AI / Computer Vision (the intelligence).** Segmentation models, morphometric quantification, and automated before/after analysis that turn cleaned data into results and figures.

**The bottom line for the lab:**

> ✅ **Eliminates the manual image-analysis bottleneck** — hundreds of particles quantified per frame.
> ✅ **Requires zero bench space and zero safety onboarding** — I work on the *data*, not the chemistry.
> ✅ **Complements your wet-lab team** rather than competing for equipment — they run experiments, I turn the output into results.
> ✅ **Remote-native by construction** — data files travel; no physical presence required.

---

## 🖼️ Results (synthetic evaluation)

**Automated before/after degradation report** — every metric moves in the physically expected direction:

<p align="center">
  <img src="results/degradation_report.png" width="90%" alt="Before vs. after degradation report">
</p>

**Live segmentation overlay** — particles detected, outlined, touching clusters split, interior voids resolved:

<p align="center">
  <img src="results/after_overlay.png" width="55%" alt="Segmentation overlay">
</p>

| Metric | Before → After | Δ | Physical meaning |
|---|---|---|---|
| Equivalent diameter | 116.5 → 40.8 px | **−65%** | fragmentation into smaller pieces |
| Circularity (`4πA/P²`) | 0.81 → 0.69 | **−15%** | more irregular outlines |
| **Edge roughness (FFT)** | 0.038 → 0.083 | **+118%** | jagged, degraded edges *(EE/DSP metric)* |
| Porosity (void fraction) | 0.004 → 0.021 | **+482%** | more pores / hollow interiors |

> *Numbers above are from the bundled synthetic generator (`--seed 7`). Swap in your own TEM/SEM stacks and the same pipeline retrains/reports without code changes.*

---

## 🔍 What it measures (per particle)

- **Area**, **equivalent diameter**, **Feret max/min** (calipers), **aspect ratio**
- **Circularity** `4πA/P²` — outline irregularity
- **Solidity** — convexity / fragmentation indicator
- **Porosity** — interior void fraction
- **Edge roughness (FFT)** — the particle outline is treated as a 1-D radial signal `r(θ)`, Fourier-transformed, and scored by high-frequency spectral energy. Smooth blob → low; degraded/jagged edge → high. *This is the signal-processing lens applied to materials morphology.*
- **Surface roughness (gradient)** — internal texture energy.

---

## 🗂️ Repository layout

```
MicroPlastic-Vision/
├── README.md
├── requirements.txt
├── generate_pitch_pdf.py            # one-command premium PDF briefing for outreach
├── src/
│   ├── generate_synthetic_data.py   # physics-inspired before/after micrographs (+ masks)
│   ├── segment_and_quantify.py      # segmentation + morphometrics (+ SAM/U-Net hook)
│   └── evaluate_degradation.py      # aggregate + publication-grade comparison figure
├── app/
│   └── app.py                       # Streamlit dashboard (upload → overlay → live metrics)
├── data/synthetic/                  # generated locally (git-ignored)
└── results/                         # figures + metric CSVs
```

---

## 🚀 Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) generate synthetic before/after micrographs
python src/generate_synthetic_data.py --n-before 20 --n-after 20 --save-masks

# 2) full before/after degradation report (figure + summary stats)
python src/evaluate_degradation.py \
    --before-dir data/synthetic/before --after-dir data/synthetic/after

# 3) single-image segmentation + overlay
python src/segment_and_quantify.py \
    --image data/synthetic/after/img_0000.png \
    --out results/after_metrics.csv --overlay results/after_overlay.png

# 4) interactive dashboard
streamlit run app/app.py

# 5) generate the outreach PDF briefing
python generate_pitch_pdf.py
```

---

## 🔌 Bringing your own data

The pipeline only ever depends on an integer **label image**, so real data drops in cleanly:

1. **Point it at your images** — TEM / SEM / optical PNG or TIFF exports.
2. **Set the scale** — `--pixel-size-um` reports microns instead of pixels.
3. **Upgrade the backend (optional)** — replace the classical segmenter with zero-shot **Segment Anything (SAM/SAM2)** or a fine-tuned **U-Net / Cellpose** in `segment_particles_sam()` (documented stub included). Nothing downstream changes.

---

## 🛠️ Design choices

- **Classical CV by default** (Otsu + distance-transform watershed) → reproducible anywhere, zero weights to download — with a clear deep-learning upgrade path.
- **Signal-processing lens** on morphology (FFT boundary roughness, gradient texture, denoising as 2-D filtering).
- **Synthetic generator grounded in reported phenomenology** — degraded particles are smaller, rougher, more porous, and more often hollow.

---

## 📄 License

MIT — free to adapt for research use.

<p align="center"><i>Built as a portable, data-agnostic demonstration of an AI/CV + signal-processing pipeline for materials-imaging characterization. Synthetic data only; no proprietary datasets included.</i></p>
