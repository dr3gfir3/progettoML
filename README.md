# GAN Pathogen Simulator

> Predict how an airborne pathogen spreads through a building over time — by learning
> the physics with a conditional GAN instead of running an expensive fluid simulation.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![License](https://img.shields.io/badge/license-No%20License-red)](#license)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Taichi](https://img.shields.io/badge/Taichi-1.7-00b4d8)](https://www.taichi-lang.org)
[![Gradio](https://img.shields.io/badge/Gradio-4.0-ff7e14)](https://www.gradio.app)

![evolution](evolution.gif)

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Demo & Results](#demo--results)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Usage](#usage)
- [Model & training details](#model--training-details)
- [License](#license)

## Overview

This project simulates the transport of an airborne pathogen (e.g. SARS-CoV-2, measles,
common cold) inside a building given its floor-plan, HVAC inlets/outlets, source locations,
and pathogen diffusion/decay parameters.

It couples:

1. a **Lattice-Boltzmann fluid solver** (Taichi, GPU/CPU) that computes the HVAC-driven
   airflow (velocity field),
2. an **advection–diffusion model** that transports and decays the pathogen concentration,
3. a **conditional GAN** (Pix2Pix-style: U-Net generator + PatchGAN discriminator) that
   learns to predict the concentration fields directly from the inputs — skipping the
   expensive physics solver at inference time.

A **Gradio** web UI lets you place sources, inlets and outlets on a floor-plan and compare
the GAN prediction against the full-physics ground truth.

## Architecture

![architecture](assets/architecture.png)

*Training pipeline:* floor-plans + HVAC/source parameters are turned into training samples
by the LBM + advection–diffusion solver (velocity field and concentration snapshots at
15/30/45/60/90/120 min). The cGAN is then trained to map the input condition (layout,
velocity, source map, diffusion, decay) to the 6 concentration maps.

At inference, only the **U-Net generator** is used — no fluid simulation required.

## Demo & Results

The animation below shows the predicted (GAN) vs. ground-truth (full physics) concentration
evolution side by side.

![evolution](evolution.gif)

A static comparison on a held-out floor-plan (generated with the trained checkpoint):

![results](assets/results_comparison.png)

> The figures above are produced from a trained model. Without a checkpoint the app still
> runs the **Ground Truth** solver; only the GAN panel needs `checkpoints/latest_G.pth`.

## Repository layout

| Path | Description |
|------|-------------|
| `simulation_engine.py` | Taichi LBM solver + advection–diffusion concentration model |
| `model.py` | `UNetGenerator` and `PatchGANDiscriminator` definitions |
| `dataset.py` | `PathogenDataset` (`torch.utils.data.Dataset`) for `.npz` samples |
| `generate.py` | Synthesizes training samples from the `layouts/` floor-plans |
| `train.py` | cGAN training loop (saves checkpoints + a training log) |
| `app.py` | Gradio UI (load layout, place sources/inlets/outlets, compare GAN vs GT) |
| `layouts/` | Building floor-plan polygons (JSON) used by the app and generator |
| `assets/` | Presentation figures (architecture diagram, results comparison) |
| `tools/generate_assets.py` | Dev script that renders the figures in `assets/` |
| `evolution.gif` | Demo of predicted vs. ground-truth evolution |
| `requirements.txt` | Python dependencies |

> Large artifacts are **not** tracked in git (see `.gitignore`): the virtual environment
> (`venv/`), the generated training set (`dataset/`, ~3.6 GB), and model checkpoints
> (`checkpoints/`, each `.pth` > 200 MB).

## Installation

Requires **Python 3.10+** and a working C++ toolchain for Taichi.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Taichi will try to use the GPU and silently fall back to CPU if unavailable.

## Usage

### 1. Generate a training dataset

```bash
python generate.py        # writes 1000 samples into dataset/
```

### 2. Train the model

```bash
python train.py           # trains the cGAN, saves checkpoints/latest_G.pth + logs
```

The app loads `checkpoints/latest_G.pth` for its GAN predictions. If that file is missing,
the **Ground Truth** panel (full physics solver) still works, while the **GAN Prediction**
panel reports a model-load error.

### 3. Run the interactive app

```bash
python app.py             # launches a local Gradio server at http://127.0.0.1:7860
```

In the UI you can:
- **Load Random Layout** — pick a floor-plan from `layouts/`
- **Place Source / Inlet / Outlet** — click on the image to add items
- adjust diffusion, decay, wind speed and HVAC radius
- **Run Ground Truth** — run the full physics solver
- **Generate GIF** — export a side-by-side animation

## Model & training details

- **Generator:** U-Net, 5 encoder / 5 decoder levels, 64→1024 channels, skip connections,
  `in_channels=6`, `out_channels=6` (one channel per time step).
- **Discriminator:** PatchGAN (InstanceNorm, 70×70 receptive field).
- **Loss:** `L_GAN (MSE) + 100 · L1 + 20 · scaled_gradient_loss` (the gradient term
  encourages physically smooth concentration fields).
- **Optimizer:** Adam (`lr=2e-4`, `betas=(0.5, 0.999)`) for both G and D.
- **Hyper-parameters:** batch size 4, 50 epochs.
- **Checkpoints:** `checkpoints/latest_G.pth` after every epoch; full
  `checkpoint_epoch_{k}.pth` every 5 epochs.

The input tensor channels are: `[layout_mask, vx, vy, source_map, diffusivity, decay]`.

## License

This project is provided **without a license**. All rights reserved by the author.
Contact the author for permission to use, modify, or redistribute.
