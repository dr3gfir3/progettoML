"""Generate presentation assets for the GAN Pathogen Simulator.

This is a development helper (not required to run the project). It uses the
locally trained checkpoint to produce a side-by-side GAN vs Ground-Truth
comparison, and matplotlib to draw the architecture schematic.

Usage:
    venv/Scripts/python tools/generate_assets.py
"""

import os
import sys
import glob
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import generate as gen  # rasterize_layout
import app as appmod  # render_frame_internal, run_* handlers

GRID = 512
ASSETS_DIR = "assets"
TIME_LABELS = ["15 min", "30 min", "45 min", "60 min", "90 min", "120 min"]
SEL_IDX = [0, 1, 3, 5]  # 15, 30, 60, 120 min


def _font(size=22):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def make_comparison():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    layouts = sorted(glob.glob("layouts/*.json"))
    fpath = layouts[0]
    print(f"Using layout: {fpath}")

    walls = gen.rasterize_layout(fpath, GRID)
    fluid = np.argwhere(walls == 0)
    pick = lambda: tuple(int(v) for v in fluid[random.randrange(len(fluid))][::-1])

    sx, sy = pick()
    ix, iy = pick()
    ox, oy = pick()
    angle = random.uniform(0, 6.28)
    speed = 0.45
    sources = [{"pos": (sy, sx)}]
    inlets = [{"pos": (iy, ix), "vel": (speed * np.cos(angle), speed * np.sin(angle))}]
    outlets = [{"pos": (oy, ox)}]

    diff, decay, radius = 0.2, 0.0005, 15.0

    print("Running GAN prediction...")
    gan_res, _ = appmod.run_simulation_auto_internal(
        walls, sources, inlets, outlets, diff, decay, radius, speed
    )
    print("Running Ground Truth solver...")
    gt_res, _ = appmod.run_gt_handler(
        walls, sources, inlets, outlets, radius, speed, diff, decay, None
    )

    def render(conc):
        return appmod.render_frame_internal(walls, sources, inlets, outlets, conc)

    gan_imgs = [render(gan_res[i] if gan_res is not None else None) for i in SEL_IDX]
    gt_imgs = [render(gt_res[i] if gt_res is not None else None) for i in SEL_IDX]

    rows = [("GAN Prediction", gan_imgs), ("Ground Truth", gt_imgs)]

    # Compose: header row (time labels) + two rows + left labels
    pad = 12
    label_w = 220
    header_h = 50
    cell = GRID
    cols = len(SEL_IDX)
    W = label_w + cols * cell + (cols + 1) * pad
    H = header_h + 2 * cell + 3 * pad

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f_big = _font(28)
    f_small = _font(22)

    d.text((pad, pad), "GAN Pathogen Simulator", fill=(20, 20, 20), font=f_big)

    for r, (label, row_imgs) in enumerate(rows):
        y0 = header_h + pad + r * (cell + pad)
        d.text((pad, y0 + cell // 2 - 14), label, fill=(20, 20, 20), font=f_small)
        for c, img in enumerate(row_imgs):
            x0 = label_w + pad + c * (cell + pad)
            im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((cell, cell))
            canvas.paste(im, (x0, y0))
            if r == 0:
                d.text(
                    (x0 + cell // 2 - 40, header_h - 34),
                    TIME_LABELS[SEL_IDX[c]],
                    fill=(20, 20, 20),
                    font=f_small,
                )

    out = os.path.join(ASSETS_DIR, "results_comparison.png")
    canvas.save(out)
    print(f"Saved {out}")


def make_architecture():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    os.makedirs(ASSETS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc="white"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=1.2, edgecolor="#333", facecolor=fc,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color=tc, fontsize=10, weight="bold")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                     arrowstyle="-|>", mutation_scale=14, color="#444", lw=1.6))

    # Inputs
    box(0.2, 3.4, 1.5, 1.0, "Floor-plan\n(layout)", "#2c7fb8")
    box(0.2, 1.9, 1.5, 1.0, "HVAC inlets /\noutlets", "#2c7fb8")
    box(0.2, 0.4, 1.5, 1.0, "Sources +\n(diff, decay)", "#2c7fb8")

    # LBM + advect
    box(2.2, 3.4, 1.7, 1.0, "LBM solver\n(Taichi)", "#41ab5d")
    box(4.2, 3.4, 1.7, 1.0, "Velocity\nfield", "#41ab5d")
    box(4.2, 1.4, 1.7, 1.0, "Advect–\ndiffuse", "#41ab5d")
    box(6.2, 1.4, 1.7, 1.0, "Concentration\nsnapshots", "#41ab5d")

    # cGAN
    box(6.2, 3.4, 1.7, 1.0, "U-Net\nGenerator", "#d95f0e")
    box(8.3, 3.4, 1.7, 1.0, "PatchGAN\nDiscriminator", "#d95f0e")
    box(8.3, 1.4, 1.7, 1.0, "Predicted\nconcentration", "#d95f0e")

    # arrows
    arrow(1.7, 3.9, 2.2, 3.9)
    arrow(1.7, 2.4, 2.2, 3.7)
    arrow(1.7, 0.9, 2.2, 3.5)
    arrow(3.9, 3.9, 4.2, 3.9)
    arrow(5.9, 3.9, 6.2, 3.9)
    arrow(5.9, 1.9, 6.2, 1.9)
    arrow(4.2, 1.9, 4.2, 1.4)
    arrow(7.9, 1.9, 8.3, 1.9)
    arrow(8.3, 3.4, 8.3, 2.4)
    # feedback from discriminator to generator
    arrow(8.3, 3.4, 6.9, 3.9)

    ax.text(5.5, 0.1, "Training data generation", ha="center", fontsize=9, style="italic", color="#555")
    ax.text(8.3, 4.9, "cGAN (Pix2Pix-style)", ha="center", fontsize=9, style="italic", color="#555")

    out = os.path.join(ASSETS_DIR, "architecture.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    random.seed(42)
    make_architecture()
    make_comparison()
