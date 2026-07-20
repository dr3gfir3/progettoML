# GAN Pathogen Simulator

An interactive simulator that predicts how an airborne pathogen (e.g. SARS-CoV-2, measles,
cold) spreads through a building over time.

The system couples a **Lattice-Boltzmann fluid solver** (for HVAC-driven airflow) with an
**advection–diffusion model** (for pathogen transport) and a **conditional GAN** that learns
to predict concentration fields directly from a floor-plan, HVAC inlets/outlets, source
locations, and pathogen diffusion/decay parameters — skipping the expensive physics
simulation at inference time. A **Gradio** web UI lets you place sources, inlets and outlets
on a floor-plan and watch the predicted vs. ground-truth concentration evolve.

![evolution](evolution.gif)

## How it works

```
 floor-plan (layout_mask)  +  HVAC inlets/outlets  +  sources  +  (diff, decay)
        │
        ▼
 ┌───────────────────────────  Training data generation  ───────────────────────────┐
 │  SimulationEngine (Taichi LBM)  ──▶  velocity field                              │
 │  advect_diffuse()                ──▶  concentration snapshots @ 15/30/.../120 min │
 └───────────────────────────────────────────────────────────────────────────────────┘
        │  (input: mask, vx, vy, source_map, diff, decay)  →  (target: 6 conc maps)
        ▼
 ┌────────────────────────────  cGAN (Pix2Pix-style)  ─────────────────────────────┐
 │  Generator: U-Net (6→6 channels)                                                 │
 │  Discriminator: PatchGAN                                                        │
 │  Loss: GAN + λ·L1 + λ·gradient (physics-aware)                                   │
 └───────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
   app.py (Gradio)  ──  interactive "GAN Prediction" vs "Ground Truth" comparison
```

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

## Notes

- The trained checkpoint is too large for GitHub. To use the GAN predictions, either train
  the model yourself (`train.py`) or obtain a checkpoint and place it at
  `checkpoints/latest_G.pth`.
- The demo `evolution.gif` shows results from a trained model.

## License

This project is provided without a license. All rights reserved by the author.
Contact the author for permission to use, modify, or redistribute.
