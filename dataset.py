import torch
from torch.utils.data import Dataset
import numpy as np
import os
import ast


class PathogenDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.files = [f for f in os.listdir(data_dir) if f.endswith(".npz")]
        self.transform = transform
        self.target_indices = [2, 4, 6, 7, 11, 14]
        self.time_labels = [15, 30, 45, 60, 90, 120]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.data_dir, self.files[idx])
        try:
            loaded = np.load(path, allow_pickle=True)

            frames = loaded["data"]

            if frames.shape[0] == 6:
                target_frames = frames
                input_frame = frames[0]

                pass
            else:

                indices = [2, 4, 6, 7, 11, 14]
                if frames.shape[0] <= 15:

                    indices = np.linspace(0, frames.shape[0] - 1, 6).astype(int)
                target_frames = frames[indices]

            sources_str = str(loaded["sources"])
            if hasattr(loaded["sources"], "item"):
                sources_str = loaded["sources"].item()

            try:
                sources = ast.literal_eval(sources_str)
            except:
                sources = []

            mask = frames[0, :, :, 0]

            vx = frames[0, :, :, 1]

            vy = frames[0, :, :, 2]

            source_map = np.zeros_like(mask, dtype=np.float32)

            diff_map = np.zeros_like(mask, dtype=np.float32)
            decay_map = np.zeros_like(mask, dtype=np.float32)

            def get_default_params(p_type):
                if p_type == "sars_cov_2":
                    return 0.2, 0.1
                if p_type == "measles":
                    return 0.2, 0.01
                if p_type == "cold":
                    return 0.2, 0.5
                return 0.2, 0.1

            if len(sources) > 0:
                s0 = sources[0]
                if "diff" in s0 and "decay" in s0:
                    dominant_d = s0["diff"]
                    dominant_dec = s0["decay"]
                else:
                    dominant_d, dominant_dec = get_default_params(s0["type"])

                diff_map[:] = dominant_d
                decay_map[:] = dominant_dec

            for s in sources:
                sr, sc = s["pos"]
                stype = s["type"]

                y_grid, x_grid = np.ogrid[: mask.shape[0], : mask.shape[1]]

                dist2 = (y_grid - sr) ** 2 + (x_grid - sc) ** 2
                source_mask = dist2 <= 5**2

                source_map[source_mask] = 1.0

            inputs = np.stack([mask, vx, vy, source_map, diff_map, decay_map], axis=0)

            targets = target_frames[:, :, :, 3]

            inputs = torch.from_numpy(inputs).float()
            targets = torch.from_numpy(targets).float()

            return inputs, targets

        except Exception as e:
            print(f"Error loading {path}: {e}")

            return torch.zeros(6, 512, 512), torch.zeros(6, 512, 512)
