import gradio as gr
import numpy as np
import taichi as ti
import torch
import cv2
import os
import random
import glob
import json
import PIL.Image
import traceback

from simulation_engine import SimulationEngine
from model import UNetGenerator


try:
    ti.init(arch=ti.gpu)
except:
    ti.init(arch=ti.cpu)


GRID_SIZE = 512
engine = None
model = None
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def get_engine():
    global engine
    if engine is None:
        engine = SimulationEngine(GRID_SIZE)
    return engine


def load_model_if_needed():
    global model
    if model is None:

        checkpoint_path = "checkpoints/latest_G.pth"
        print(f"Loading model from {checkpoint_path}...")
        try:
            m = UNetGenerator(in_channels=6, out_channels=6).to(device)
            state = torch.load(checkpoint_path, map_location=device)
            if "G_state_dict" in state:
                m.load_state_dict(state["G_state_dict"])
            else:
                m.load_state_dict(state)
            m.eval()
            model = m
            print("Model loaded.")
        except Exception as e:
            print(f"Error loading model: {e}")


def render_frame_internal(
    layout_mask, sources, inlets, outlets, conc_map, show_wind=False
):

    if layout_mask is None:
        return np.ones((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8) * 200

    base = np.ones((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8) * 255
    base[layout_mask == 1] = [50, 50, 50]

    eng = get_engine()

    if show_wind:
        vel = eng.get_velocity()
        mag = np.sqrt(vel[:, :, 0] ** 2 + vel[:, :, 1] ** 2)
        if mag.max() > 0:
            norm_mag = (mag / mag.max() * 255).astype(np.uint8)
            base[:, :, 0] = np.where(
                norm_mag > 10, base[:, :, 0] - norm_mag * 0.8, base[:, :, 0]
            ).astype(np.uint8)
            base[:, :, 1] = np.where(
                norm_mag > 10, base[:, :, 1] - norm_mag * 0.4, base[:, :, 1]
            ).astype(np.uint8)

    if conc_map is not None:
        mx = conc_map.max()
        if mx > 0:
            c_norm = (conc_map / mx * 255).astype(np.uint8)
            base[:, :, 1] = np.where(c_norm > 20, base[:, :, 1] - c_norm, base[:, :, 1])
            base[:, :, 2] = np.where(c_norm > 20, base[:, :, 2] - c_norm, base[:, :, 2])

    img = base.copy()

    for s in sources:
        y, x = s["pos"]
        cv2.circle(img, (x, y), 8, (255, 0, 255), -1)
        cv2.circle(img, (x, y), 8, (0, 0, 0), 1)

    for i in inlets:
        y, x = i["pos"]
        cv2.circle(img, (x, y), 8, (0, 255, 0), -1)
        vx, vy = i["vel"]
        end = (int(x + vx * 30), int(y + vy * 30))
        cv2.arrowedLine(img, (x, y), end, (0, 255, 0), 2)

    for o in outlets:
        y, x = o["pos"]
        cv2.circle(img, (x, y), 8, (0, 0, 255), -1)

    return img


def run_simulation_auto_internal(
    layout_mask, sources, inlets, outlets, diff, decay, radius, speed
):
    load_model_if_needed()
    eng = get_engine()

    if layout_mask is None:
        return None, "No Layout"

    eng.reset()
    eng.set_walls(layout_mask)
    steps_lbm = 200
    for _ in range(steps_lbm):
        for i in inlets:
            iy, ix = i["pos"]
            vx, vy = i["vel"]
            eng.apply_hvac_force(ix, iy, vx, vy, radius)
        for o in outlets:
            oy, ox = o["pos"]
            eng.apply_sink_force(ox, oy, speed, radius)
        eng.lbm_step(1.1)

    mask = torch.tensor(layout_mask, dtype=torch.float32).unsqueeze(0)
    vel = eng.get_velocity()
    vx = torch.tensor(vel[:, :, 0], dtype=torch.float32).unsqueeze(0)
    vy = torch.tensor(vel[:, :, 1], dtype=torch.float32).unsqueeze(0)

    src_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for s in sources:
        sy, sx = s["pos"]
        cv2.circle(src_map, (sx, sy), 15, 1.0, -1)
    src = torch.tensor(src_map, dtype=torch.float32).unsqueeze(0)

    d_map = torch.full_like(mask, diff)
    dec_map = torch.full_like(mask, decay)

    inp = torch.cat([mask, vx, vy, src, d_map, dec_map], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(inp)

    gan_res = out.squeeze(0).cpu().numpy()
    return gan_res, "Prediction Updated"


def master_update(
    evt: gr.SelectData,
    trigger_type,
    layout_mask,
    sources,
    inlets,
    outlets,
    gan_res,
    gt_res,
    tool,
    diff,
    decay,
    speed,
    radius,
    time_step,
    view_mode,
):

    msg = "Updating..."

    if trigger_type == "click" and evt is not None:
        x, y = evt.index[0], evt.index[1]

        if tool == "Place Source":
            sources.append({"pos": (y, x)})
        elif tool == "Place Inlet":
            angle = random.uniform(0, 6.28)
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed
            inlets.append({"pos": (y, x), "vel": (vx, vy)})
        elif tool == "Place Outlet":
            outlets.append({"pos": (y, x)})

    if trigger_type == "load":
        layout_dir = "layouts/"
        json_files = glob.glob(os.path.join(layout_dir, "*.json"))
        if json_files:
            fpath = random.choice(json_files)
            with open(fpath, "r") as f:
                data = json.load(f)
            bbox = data["bbox"]
            min_x, min_y = bbox["min"]
            max_x, max_y = bbox["max"]
            scale = GRID_SIZE / max(max_x - min_x, max_y - min_y)

            img = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)

            def to_pix(pt):
                px = int((pt[0] - min_x) * scale)
                py = int((pt[1] - min_y) * scale)
                return (px, GRID_SIZE - 1 - py)

            verts = np.array([to_pix(v) for v in data["verts"]])
            cv2.fillPoly(img, [verts], 255)

            layout_mask = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.int32)
            layout_mask[img > 127] = 0

            sources = []
            inlets = []
            outlets = []
            gan_res = None
            gt_res = None
            msg = f"Loaded {os.path.basename(fpath)}"

            eng = get_engine()
            eng.reset()
            eng.set_walls(layout_mask)
        else:
            msg = "Error: Layout files not found"

    if trigger_type == "clear":
        sources = []
        inlets = []
        outlets = []
        gan_res = None
        gt_res = None
        msg = "Items Cleared"

    needs_sim = trigger_type in ["click", "load", "clear", "param"]

    if needs_sim and layout_mask is not None:
        try:
            gan_res, sim_msg = run_simulation_auto_internal(
                layout_mask, sources, inlets, outlets, diff, decay, radius, speed
            )
            msg = sim_msg
        except Exception as e:
            traceback.print_exc()
            msg = f"Sim Error: {e}"

    show_wind = view_mode == "Wind Field"

    gan_conc = None
    if gan_res is not None:
        t_idx = int(time_step)
        if 0 <= t_idx < len(gan_res):
            gan_conc = gan_res[t_idx]

    gt_conc = None
    if gt_res is not None:
        t_idx = int(time_step)
        if 0 <= t_idx < len(gt_res):
            gt_conc = gt_res[t_idx]

    img_gan = render_frame_internal(
        layout_mask, sources, inlets, outlets, gan_conc, show_wind
    )
    img_gt = render_frame_internal(
        layout_mask, sources, inlets, outlets, gt_conc, show_wind
    )

    return layout_mask, sources, inlets, outlets, gan_res, gt_res, img_gan, img_gt, msg


def run_gt_handler(
    layout_mask, sources, inlets, outlets, radius, speed, diff, decay, gan_res
):
    if layout_mask is None:
        return np.array([]), "No Layout"

    eng = get_engine()
    eng.set_params(diff, decay)
    eng.conc.fill(0)
    eng.conc_new.fill(0)

    snapshots = []
    save_steps = [188, 375, 562, 750, 1125, 1500]
    total_steps = 1501

    for step in range(total_steps):
        for i in inlets:
            iy, ix = i["pos"]
            vx, vy = i["vel"]
            eng.apply_hvac_force(ix, iy, vx, vy, radius)
        for o in outlets:
            oy, ox = o["pos"]
            eng.apply_sink_force(ox, oy, speed, radius)
        eng.lbm_step(1.1)

        if step < 1500:
            for s in sources:
                sy, sx = s["pos"]
                eng.add_source_blob(sx, sy, 15.0, 20.0)

        for _ in range(4):
            eng.advect_diffuse(0.25)

        if step in save_steps:
            snapshots.append(eng.get_concentration())

    res = np.array(snapshots)
    if res.max() > 0:
        res /= res.max()

    return res, "GT Complete"


def generate_gif_handler(layout_mask, sources, inlets, outlets, gan_result, gt_result):
    if gan_result is None and gt_result is None:
        return None

    frames = []
    time_labels = ["15 min", "30 min", "45 min", "60 min", "90 min", "120 min"]
    max_steps = 6
    if gan_result is not None:
        max_steps = min(max_steps, len(gan_result))
    if gt_result is not None:
        max_steps = min(max_steps, len(gt_result))

    for t in range(max_steps):
        gan_c = gan_result[t] if gan_result is not None else None
        gt_c = gt_result[t] if gt_result is not None else None

        i_gan = render_frame_internal(layout_mask, sources, inlets, outlets, gan_c)
        i_gt = render_frame_internal(layout_mask, sources, inlets, outlets, gt_c)

        i_gan = cv2.putText(
            i_gan,
            f"GAN: {time_labels[t]}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )
        i_gt = cv2.putText(
            i_gt,
            f"GT: {time_labels[t]}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )

        combined = np.hstack([i_gan, i_gt])
        frames.append(PIL.Image.fromarray(combined))

    if not frames:
        return None

    out_path = "evolution.gif"
    frames[0].save(
        out_path, save_all=True,         append_images=frames[1:], duration=500, loop=0
    )
    return out_path


with gr.Blocks(title="GAN Pathogen Simulator") as app:
    gr.Markdown("# GAN Pathogen Simulator")

    layout_s = gr.State(None)
    sources_s = gr.State([])
    inlets_s = gr.State([])
    outlets_s = gr.State([])
    gan_s = gr.State(None)
    gt_s = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            image_gan = gr.Image(
                label="GAN Prediction", interactive=False, height=512, width=512
            )
        with gr.Column(scale=1):
            image_gt = gr.Image(
                label="Ground Truth", interactive=False, height=512, width=512
            )

    with gr.Row():
        time_slider = gr.Slider(0, 5, value=5, step=1, label="Time Step (15->120min)")
        view_radio = gr.Radio(["None", "Wind Field"], label="Overlay", value="None")

    with gr.Row():
        tool_radio = gr.Radio(
            ["Place Source", "Place Inlet", "Place Outlet"],
            label="Tool",
            value="Place Source",
        )
        status = gr.Textbox(label="Status", value="Init", interactive=False)

    with gr.Accordion("Controls", open=True):
        with gr.Row():
            load_btn = gr.Button("Load Random Layout")
            clear_btn = gr.Button("Clear Items")
            gt_btn = gr.Button("Run Ground Truth")
            gif_btn = gr.Button("Generate GIF", variant="primary")

        with gr.Row():
            diff_slider = gr.Slider(0.0, 0.5, value=0.2, label="Diffusion")
            decay_slider = gr.Slider(0.0, 0.001, value=0.0005, label="Decay")
            speed_slider = gr.Slider(0.1, 1.0, value=0.45, label="Wind Speed")
            radius_slider = gr.Slider(5.0, 30.0, value=15.0, label="HVAC Radius")

    with gr.Row():
        gif_out = gr.Image(label="Evolution GIF", height=300)

    all_inputs = [
        layout_s,
        sources_s,
        inlets_s,
        outlets_s,
        gan_s,
        gt_s,
        tool_radio,
        diff_slider,
        decay_slider,
        speed_slider,
        radius_slider,
        time_slider,
        view_radio,
    ]

    all_outputs = [
        layout_s,
        sources_s,
        inlets_s,
        outlets_s,
        gan_s,
        gt_s,
        image_gan,
        image_gt,
        status,
    ]

    def wrap_click(evt: gr.SelectData, *args):
        return master_update(evt, "click", *args)

    def wrap_load(*args):
        return master_update(None, "load", *args)

    def wrap_clear(*args):
        return master_update(None, "clear", *args)

    def wrap_param(*args):
        return master_update(None, "param", *args)

    def wrap_view(*args):
        return master_update(None, "view", *args)

    image_gan.select(wrap_click, inputs=all_inputs, outputs=all_outputs)

    load_btn.click(wrap_load, inputs=all_inputs, outputs=all_outputs)
    clear_btn.click(wrap_clear, inputs=all_inputs, outputs=all_outputs)

    for p in [diff_slider, decay_slider, speed_slider, radius_slider]:
        p.release(wrap_param, inputs=all_inputs, outputs=all_outputs)

    time_slider.change(wrap_view, inputs=all_inputs, outputs=all_outputs)
    view_radio.change(wrap_view, inputs=all_inputs, outputs=all_outputs)

    gt_inputs = [
        layout_s,
        sources_s,
        inlets_s,
        outlets_s,
        radius_slider,
        speed_slider,
        diff_slider,
        decay_slider,
        gan_s,
    ]

    def gt_update_wrapper(*args):
        res, msg = run_gt_handler(*args)
        return res, msg

    gt_btn.click(gt_update_wrapper, inputs=gt_inputs, outputs=[gt_s, status]).then(
        wrap_view, inputs=all_inputs, outputs=all_outputs
    )

    gif_btn.click(
        generate_gif_handler,
        inputs=[layout_s, sources_s, inlets_s, outlets_s, gan_s, gt_s],
        outputs=[gif_out],
    )

    app.load(wrap_load, inputs=all_inputs, outputs=all_outputs)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1")
