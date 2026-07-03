"""
generate_pitch_pdf.py
=====================
Generate a concise, premium 2-page technical briefing:

    Project_Briefing_MicroPlastic_Vision.pdf

Only dependency is ReportLab:

    pip install reportlab

Run:

    python generate_pitch_pdf.py

If results/degradation_report.png exists it is embedded automatically.
"""

from __future__ import annotations

import os
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak,
                                Paragraph, Spacer, Table, TableStyle,
                                PageTemplate)


# --------------------------------------------------------------------------- #
# Brand palette
# --------------------------------------------------------------------------- #
NAVY = colors.HexColor("#1F3A5F")
TEAL = colors.HexColor("#2E7D6E")
LIGHT = colors.HexColor("#EEF2F7")
GREY = colors.HexColor("#555555")

OUT_PDF = "Project_Briefing_MicroPlastic_Vision.pdf"
FIGURE = os.path.join("results", "degradation_report.png")

CONTACT = {
    "name": "Nili Rahmani",
    "role": "Applied AI & Data Researcher  |  MSc Electrical Engineering",
    "email": "nilrahmani100@gmail.com",
    "phone": "226-978-0787",
    "repo": "github.com/NiliRahmani/MicroPlasticVision",
}


# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #
def build_styles():
    ss = getSampleStyleSheet()
    styles = {}
    styles["h2"] = ParagraphStyle(
        "h2", fontName="Helvetica-Bold", fontSize=13, leading=16,
        textColor=colors.white)
    styles["body"] = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=9.6, leading=13.5,
        textColor=colors.HexColor("#222222"), alignment=TA_JUSTIFY,
        spaceAfter=5)
    styles["bullet"] = ParagraphStyle(
        "bullet", parent=styles["body"], leftIndent=13, alignment=TA_LEFT,
        spaceAfter=3)
    styles["cell"] = ParagraphStyle(
        "cell", fontName="Helvetica", fontSize=8.8, leading=11.5,
        textColor=colors.HexColor("#222222"))
    styles["cellhdr"] = ParagraphStyle(
        "cellhdr", fontName="Helvetica-Bold", fontSize=8.9, leading=11.5,
        textColor=colors.white)
    styles["cellkey"] = ParagraphStyle(
        "cellkey", fontName="Helvetica-Bold", fontSize=8.8, leading=11.5,
        textColor=NAVY)
    styles["caption"] = ParagraphStyle(
        "caption", fontName="Helvetica-Oblique", fontSize=8.3, leading=10.5,
        textColor=GREY, alignment=TA_CENTER, spaceBefore=3)
    return styles


# --------------------------------------------------------------------------- #
# Reusable flowables
# --------------------------------------------------------------------------- #
def banner(text, styles, color=NAVY):
    t = Table([[Paragraph(text, styles["h2"])]], colWidths=[6.9 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), color),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def bullets(items, styles):
    return [Paragraph(f"&bull;&nbsp;&nbsp;{it}", styles["bullet"]) for it in items]


def metrics_table(styles):
    header = ["Metric", "Before", "After", "Change", "Physical meaning"]
    rows = [
        ["Equivalent diameter", "123.0 px", "42.9 px", "-65%", "fragmentation into smaller pieces"],
        ["Circularity (4piA/P^2)", "0.84", "0.68", "-19%", "more irregular outlines"],
        ["Edge roughness (FFT)*", "0.022", "0.091", "+304%", "jagged, degraded edges"],
        ["Porosity (void fraction)", "0.004", "0.025", "+476%", "more pores / hollow interiors"],
    ]
    data = [[Paragraph(h, styles["cellhdr"]) for h in header]]
    for r in rows:
        data.append([
            Paragraph(r[0], styles["cellkey"]),
            Paragraph(r[1], styles["cell"]),
            Paragraph(r[2], styles["cell"]),
            Paragraph(f"<b>{r[3]}</b>", styles["cell"]),
            Paragraph(r[4], styles["cell"]),
        ])
    t = Table(data, colWidths=[1.55 * inch, 0.78 * inch, 0.78 * inch,
                               0.72 * inch, 2.57 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D0DB")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


# --------------------------------------------------------------------------- #
# Page furniture: compact cover banner on page 1, footer everywhere
# --------------------------------------------------------------------------- #
COVER_H = 1.55 * inch


def make_page_decorator():
    def decorate(canvas, doc):
        canvas.saveState()
        w, h = letter
        if doc.page == 1:
            canvas.setFillColor(NAVY)
            canvas.rect(0, h - COVER_H, w, COVER_H, fill=1, stroke=0)
            canvas.setFillColor(TEAL)
            canvas.rect(0, h - COVER_H - 0.11 * inch, w, 0.11 * inch,
                        fill=1, stroke=0)
            canvas.setFillColor(colors.white)
            canvas.setFont("Helvetica-Bold", 22)
            canvas.drawString(0.9 * inch, h - 0.82 * inch, "MicroPlastic-Vision")
            canvas.setFont("Helvetica", 11.5)
            canvas.drawString(0.9 * inch, h - 1.12 * inch,
                              "Technical Briefing  &  Remote Collaboration Proposal")
            canvas.setFont("Helvetica-Oblique", 9.5)
            canvas.drawString(0.9 * inch, h - 1.36 * inch,
                              "An automated AI + signal-processing layer for "
                              "materials-imaging characterization")
        canvas.setStrokeColor(colors.HexColor("#C7D0DB"))
        canvas.setLineWidth(0.5)
        canvas.line(0.9 * inch, 0.7 * inch, w - 0.9 * inch, 0.7 * inch)
        canvas.setFillColor(GREY)
        canvas.setFont("Helvetica", 7.8)
        canvas.drawString(0.9 * inch, 0.54 * inch,
                          f"{CONTACT['name']}  |  {CONTACT['email']}  |  "
                          f"{CONTACT['phone']}")
        canvas.drawRightString(w - 0.9 * inch, 0.54 * inch,
                               f"{CONTACT['repo']}   ·   page {doc.page}")
        canvas.restoreState()
    return decorate


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build():
    S = build_styles()
    doc = BaseDocTemplate(
        OUT_PDF, pagesize=letter,
        leftMargin=0.9 * inch, rightMargin=0.9 * inch,
        topMargin=0.9 * inch, bottomMargin=0.9 * inch,
        title="Project Briefing - MicroPlastic-Vision",
        author=CONTACT["name"], subject="Remote AI/Data Collaboration Proposal",
        creator=CONTACT["name"])

    w, h = letter
    frame_first = Frame(0.9 * inch, 0.85 * inch, w - 1.8 * inch,
                        h - 0.85 * inch - (COVER_H + 0.25 * inch), id="first")
    frame_rest = Frame(0.9 * inch, 0.85 * inch, w - 1.8 * inch,
                       h - 1.7 * inch, id="rest")
    deco = make_page_decorator()
    doc.addPageTemplates([
        PageTemplate(id="First", frames=[frame_first], onPage=deco),
        PageTemplate(id="Rest", frames=[frame_rest], onPage=deco),
    ])

    story = []

    # ---- Page 1: summary + dual advantage + metrics ----------------------- #
    story += [
        Spacer(1, 0.05 * inch),
        banner("Executive Summary", S, NAVY),
        Spacer(1, 0.06 * inch),
        Paragraph(
            "MicroPlastic-Vision is a working, portable computational layer that "
            "converts microplastic micrographs into reproducible, publication-grade "
            "measurements. It targets a concrete bottleneck: recent electron-tomography "
            "work on photocatalytically degraded micro- and nanoplastics characterizes "
            "degradation <b>qualitatively</b> - visually comparing 'sharp breaks vs. "
            "smooth shapes' and hand-measuring a few particles. That manual step is "
            "slow, hard to reproduce, and does not scale. This pipeline automates it: "
            "the wet-lab team exports images and receives segmented, sized, and "
            "characterized particle populations plus a ready-to-publish before/after "
            "figure - in seconds, on a laptop, with <b>no bench space and no lab "
            "onboarding</b>.", S["body"]),
        Spacer(1, 0.04 * inch),
        banner("The Dual Advantage: A Low-Onboarding Computational Layer", S, TEAL),
        Spacer(1, 0.06 * inch),
    ]
    story += bullets([
        "<b>Electrical Engineering / Signal Processing</b> handles the raw front end - "
        "noisy micrographs, force curves, and sensor logs are signals; denoising and "
        "FFT feature extraction are native, so researchers need not become data engineers.",
        "<b>Applied AI / Computer Vision</b> supplies the intelligence - segmentation "
        "and morphometric quantification that turn cleaned data into results and figures.",
        "<b>Net effect:</b> zero bench space, zero safety onboarding, and a workflow "
        "that complements in-person researchers instead of competing for equipment.",
    ], S)
    story += [
        Spacer(1, 0.05 * inch),
        banner("Synthetic Evaluation Metrics &amp; ROI (seed 42)", S, NAVY),
        Spacer(1, 0.06 * inch),
        Paragraph("Every metric moves in the physically expected direction for "
                  "degradation, validating that the automated measurements are "
                  "meaningful and paper-ready:", S["body"]),
        metrics_table(S),
        Paragraph("* Edge roughness (FFT): the particle outline is treated as a 1-D "
                  "radial signal r(theta), Fourier-transformed, and scored on "
                  "high-frequency spectral energy - a signal-processing lens on morphology.",
                  S["caption"]),
    ]

    story.append(PageBreak())

    # ---- Page 2: pipeline + integration + engagement + figure ------------- #
    story += [
        banner("Pipeline Architecture &amp; Seamless Wet-Lab Integration", S, NAVY),
        Spacer(1, 0.06 * inch),
    ]
    story += bullets([
        "<b>Ingest</b> - TEM / SEM / optical micrographs (PNG/TIFF) at any scale, "
        "exported directly from the microscope; set microns-per-pixel for physical units.",
        "<b>Denoise &amp; segment</b> - median/Gaussian filtering, then Otsu + "
        "distance-transform watershed by default, with a one-line swap to zero-shot "
        "SAM/SAM2 or a fine-tuned U-Net for dense production stacks.",
        "<b>Quantify &amp; report</b> - per-particle size, Feret calipers, circularity, "
        "solidity, porosity, and FFT roughness, aggregated into before/after "
        "distributions, a CSV, and a publication-grade figure.",
    ], S)
    story += [
        Spacer(1, 0.02 * inch),
        Paragraph("The pipeline only ever depends on a label image, so real lab data "
                  "drops in with no code changes - converting a multi-hour manual task "
                  "into a seconds-long scripted one that scales to <b>hundreds of "
                  "particles per frame</b>.", S["body"]),
        Spacer(1, 0.04 * inch),
        banner("Proposed Engagement", S, TEAL),
        Spacer(1, 0.06 * inch),
    ]
    story += bullets([
        "<b>Role:</b> remote AI/data collaborator - the computational layer for the "
        "lab's imaging and characterization outputs, extendable to adhesion/force-curve "
        "time-series analysis.",
        "<b>Onboarding cost:</b> effectively zero - productive as soon as example files "
        "are shared; no bench space or safety training required.",
        "<b>Next step:</b> a short call to demo the live pipeline on sample data and "
        "pick the highest-value first dataset.",
    ], S)

    if os.path.exists(FIGURE):
        story += [
            Spacer(1, 0.06 * inch),
            Image(FIGURE, width=4.35 * inch, height=3.56 * inch, kind="proportional"),
            Paragraph("Automated before/after degradation report produced by the "
                      "pipeline. Repository: " + CONTACT["repo"] + "  ·  "
                      + date.today().strftime("%B %Y"), S["caption"]),
        ]

    doc.build(story)
    print(f"Wrote {os.path.abspath(OUT_PDF)}")


if __name__ == "__main__":
    build()
