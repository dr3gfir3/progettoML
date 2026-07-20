import numpy as np
import random
import json
import cv2
import os
import time
import glob


GRID_SIZE = 512
SNAPSHOT_STEPS = [188, 375, 562, 750, 1125, 1500]

PATHOGEN_PROFILES = {
    "sars_cov2": {"decay": (0.05, 0.15), "diff": (0.15, 0.25)},
    "measles": {"decay": (0.001, 0.02), "diff": (0.2, 0.3)},
    "cold": {"decay": (0.4, 0.6), "diff": (0.15, 0.25)},
    "random_low": {"decay": (0.0, 0.1), "diff": (0.02, 0.1)},
    "random_high": {"decay": (0.1, 0.5), "diff": (0.2, 0.4)},
}


def sample_params():

    if random.random() < 0.7:
        key = random.choice(list(PATHOGEN_PROFILES.keys()))
        prof = PATHOGEN_PROFILES[key]
        dec = random.uniform(*prof["decay"])
        diff = random.uniform(*prof["diff"])
        name = key
    else:

        dec = random.uniform(0.0, 0.5)
        diff = random.uniform(0.02, 0.3)
        name = "random_full"

    return name, diff, dec


def rasterize_layout(json_path, size=GRID_SIZE):

    with open(json_path, "r") as f:
        data = json.load(f)
    bbox = data["bbox"]
    min_x, min_y = bbox["min"]
    max_x, max_y = bbox["max"]
    scale = size / max(max_x - min_x, max_y - min_y)
    img = np.zeros((size, size), dtype=np.uint8)

    def to_pix(pt):
        px = int((pt[0] - min_x) * scale)
        py = int((pt[1] - min_y) * scale)
        return (px, size - 1 - py)

    verts = np.array([to_pix(v) for v in data["verts"]])
    cv2.fillPoly(img, [verts], 255)

    walls = np.ones((size, size), dtype=np.int32)
    walls[img > 127] = 0
    return walls


def save_sample_v14(output_dir, idx, walls, vel, conc_stack, active_sources, diff, dec):

    dummy_frames = np.zeros((16, GRID_SIZE, GRID_SIZE, 4), dtype=np.float32)

    dummy_frames[0, :, :, 0] = walls
    dummy_frames[0, :, :, 1] = vel[:, :, 0]
    dummy_frames[0, :, :, 2] = vel[:, :, 1]

    mapping = {2: 0, 4: 1, 6: 2, 7: 3, 11: 4, 14: 5}

    for d_idx, s_idx in mapping.items():
        if s_idx < len(conc_stack):
            dummy_frames[d_idx, :, :, 3] = conc_stack[s_idx]

    fname = os.path.join(output_dir, f"sample_{idx:05d}.npz")
    np.savez_compressed(fname, data=dummy_frames, sources=str(active_sources))


def setup_dense_scenario(walls, grid_size=GRID_SIZE):

    fluid_indices = np.argwhere(walls == 0)
    if len(fluid_indices) < 100:
        return None

    num_inlets = random.randint(1, 4)
    inlets = []
    for _ in range(num_inlets):
        pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
        x, y = pt[1], pt[0]

        angle = random.uniform(0, 6.28)
        speed = random.uniform(0.2, 0.45)
        vx = speed * np.cos(angle)
        vy = speed * np.sin(angle)
        radius = 12.0
        inlets.append((x, y, vx, vy, radius))

    p_name = "high_diff_dense"
    dec = random.uniform(0.0001, 0.002)
    diff = random.uniform(0.2, 0.6)

    num_sources = random.randint(1, 4)
    active_sources = []
    source_map = np.zeros((grid_size, grid_size), dtype=np.float32)

    for _ in range(num_sources):
        pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
        sx, sy = pt[1], pt[0]

        active_sources.append(
            {
                "pos": (int(sy), int(sx)),
                "type": p_name,
                "diff": float(diff),
                "decay": float(dec),
            }
        )
        cv2.circle(source_map, (sx, sy), 15, 1.0, -1)

    return inlets, active_sources, diff, dec


def setup_near_source_scenario(walls, grid_size=GRID_SIZE):

    fluid_indices = np.argwhere(walls == 0)
    if len(fluid_indices) < 100:
        return None

    active_sources = []
    source_map = np.zeros((grid_size, grid_size), dtype=np.float32)

    p_name = "high_diff"
    dec = random.uniform(0.0001, 0.002)
    diff = random.uniform(0.2, 0.6)

    pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
    sy, sx = pt[0], pt[1]
    primary_source = (sx, sy)

    active_sources.append(
        {
            "pos": (int(sy), int(sx)),
            "type": p_name,
            "diff": float(diff),
            "decay": float(dec),
        }
    )
    cv2.circle(source_map, (sx, sy), 5, 1.0, -1)

    inlets = []
    num_inlets = random.randint(1, 3)

    sx, sy = primary_source
    near_candidates = []

    r_min = max(0, sy - 80)
    r_max = min(grid_size, sy + 80)
    c_min = max(0, sx - 80)
    c_max = min(grid_size, sx + 80)

    local_walls = walls[r_min:r_max, c_min:c_max]
    local_coords = np.argwhere(local_walls == 0)

    for lr, lc in local_coords:
        gr = r_min + lr
        gc = c_min + lc
        dist = np.sqrt((gr - sy) ** 2 + (gc - sx) ** 2)
        if 30 < dist < 80:
            near_candidates.append((gc, gr))

    if not near_candidates:
        near_candidates = [(pt[1], pt[0]) for pt in fluid_indices]

    ix, iy = random.choice(near_candidates)

    angle_to_source = np.arctan2(sy - iy, sx - ix)

    if random.random() < 0.5:
        angle = angle_to_source + random.uniform(-0.5, 0.5)
    else:
        angle = random.uniform(0, 6.28)

    speed = random.uniform(0.3, 0.5)
    vx = speed * np.cos(angle)
    vy = speed * np.sin(angle)
    radius = 15.0
    inlets.append((ix, iy, vx, vy, radius))

    for _ in range(num_inlets - 1):
        pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
        ix, iy = pt[1], pt[0]
        angle = random.uniform(0, 6.28)
        speed = random.uniform(0.2, 0.4)
        inlets.append((ix, iy, speed * np.cos(angle), speed * np.sin(angle), 12.0))

    return inlets, active_sources, diff, dec


def setup_wind_scenario(walls, grid_size=GRID_SIZE):

    fluid_indices = np.argwhere(walls == 0)
    if len(fluid_indices) < 100:
        return None

    pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
    sy, sx = pt[0], pt[1]

    angle = random.uniform(0, 6.28)
    dx = np.cos(angle)
    dy = np.sin(angle)

    inlets = []

    inlet_pos = None
    dist_candidates = [30, 50, 80, 100, 120]
    random.shuffle(dist_candidates)

    for dist in dist_candidates:
        ix = int(sx - dx * dist)
        iy = int(sy - dy * dist)
        if 0 <= ix < grid_size and 0 <= iy < grid_size:
            if walls[iy, ix] == 0:
                inlet_pos = (ix, iy)
                break

    if inlet_pos:
        ix, iy = inlet_pos
        speed = random.uniform(0.5, 0.95)
        radius = 12.0
        inlets.append((ix, iy, dx * speed, dy * speed, radius))
    else:

        pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
        ix, iy = pt[1], pt[0]
        angle = random.uniform(0, 6.28)
        speed = random.uniform(0.4, 0.8)
        inlets.append((ix, iy, np.cos(angle) * speed, np.sin(angle) * speed, 12.0))

    if random.random() < 0.3:
        num_extra = random.randint(1, 2)
        for _ in range(num_extra):
            pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
            ex, ey = pt[1], pt[0]
            e_ang = random.uniform(0, 6.28)
            e_spd = random.uniform(0.3, 0.6)
            inlets.append((ex, ey, np.cos(e_ang) * e_spd, np.sin(e_ang) * e_spd, 10.0))

    active_sources = []

    p_name = "wind_aligned"
    dec = random.uniform(0.0001, 0.001)
    diff = random.uniform(0.01, 0.15)

    active_sources.append(
        {
            "pos": (int(sy), int(sx)),
            "type": p_name,
            "diff": float(diff),
            "decay": float(dec),
        }
    )

    if random.random() < 0.4:
        num_ex_src = random.randint(1, 2)
        for _ in range(num_ex_src):
            pt = fluid_indices[random.randint(0, len(fluid_indices) - 1)]
            ex, ey = pt[1], pt[0]
            active_sources.append(
                {
                    "pos": (int(ey), int(ex)),
                    "type": "random",
                    "diff": diff,
                    "decay": dec,
                }
            )

    return inlets, active_sources, diff, dec


def generate_dataset(target_samples=1000, output_dir="dataset", layout_dir="layouts"):

    import glob
    from simulation_engine import SimulationEngine

    os.makedirs(output_dir, exist_ok=True)
    json_files = glob.glob(os.path.join(layout_dir, "*.json"))

    solver = SimulationEngine(GRID_SIZE)

    print(f"Generating Dataset: {target_samples} samples -> {output_dir}")

    for idx in range(target_samples):
        layout_path = random.choice(json_files)
        walls = rasterize_layout(layout_path, GRID_SIZE)

        strat = random.choice(["dense", "near", "wind"])

        res = None
        if strat == "dense":
            res = setup_dense_scenario(walls)
        elif strat == "near":
            res = setup_near_source_scenario(walls)
        elif strat == "wind":
            res = setup_wind_scenario(walls)

        if res is None:
            continue

        inlets, active_sources, diff, dec = res

        solver.set_walls(walls)
        solver.reset()
        solver.set_params(diff, dec)

        snapshots = []
        valid = True

        burn_steps = 200 if strat == "wind" else 100
        for _ in range(burn_steps):
            for ix, iy, ivx, ivy, ir in inlets:
                solver.apply_hvac_force(ix, iy, ivx, ivy, ir)
            solver.lbm_step(1.1)

        for step in range(1501):
            for ix, iy, ivx, ivy, ir in inlets:
                solver.apply_hvac_force(ix, iy, ivx, ivy, ir)

            solver.lbm_step(1.1)

            if step < 1500:
                for s in active_sources:
                    sy, sx = s["pos"]

                    intensity = 20.0 if strat in ["dense", "wind"] else 5.0
                    radius = 15.0 if strat in ["dense", "wind"] else 5.0
                    solver.add_source_blob(sx, sy, radius, intensity)

            substeps = 4
            for _ in range(substeps):
                solver.advect_diffuse(1.0 / substeps)

            if step in SNAPSHOT_STEPS:
                c = solver.get_concentration()
                if np.isnan(c).any():
                    print(f"NaN at {step}, skipping.")
                    valid = False
                    break
                snapshots.append(c)

        if valid and len(snapshots) == 6:
            conc_stack = np.array(snapshots)
            mx = conc_stack.max()
            if mx > 1e-6:
                conc_stack /= mx

            vel = solver.get_velocity()
            save_sample_v14(
                output_dir, idx, walls, vel, conc_stack, active_sources, diff, dec
            )

            print(
                f"[{idx+1}/{target_samples}] Saved {output_dir}/sample_{idx:05d}.npz ({strat.upper()} D={diff:.3f})"
            )


if __name__ == "__main__":

    try:
        ti.init(arch=ti.gpu)
    except:
        pass
    generate_dataset(output_dir="dataset", layout_dir="layouts")
