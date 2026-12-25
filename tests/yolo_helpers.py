import numpy as np
import torch
from ultralytics import YOLO

from src.common import PruningMask


def load_dense(model_name, device="cpu"):
    """Pretrained COCO detector (downloads <name>.pt on first use)."""
    return YOLO(f"{model_name}.pt").model.float().eval().to(device)


def random_mask(group_map, fraction=0.25, seed=0):
    """Kill the same fraction of randomly chosen channels in every group."""
    rng = np.random.default_rng(seed)
    mask = PruningMask.all_alive(group_map)
    for g in group_map:
        dead = rng.choice(g.num_channels, int(g.num_channels * fraction), replace=False)
        mask.masks[g.group_id][dead] = False
    return mask


def predict(model, x):
    """Decoded detections in eval mode."""
    model.eval()
    with torch.no_grad():
        out = model(x)
    return out[0] if isinstance(out, (tuple, list)) else out
