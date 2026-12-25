"""Prune one layer at a time and measure the loss increase on images not used to choose the channels.

Usage: python scripts/layer_damage.py --weights weights/yolov8n.pt --signals runs/signals/yolov8n.npz \
           --images datasets/coco128/images/train2017
Channels are chosen on half0 of the signals, the loss is measured on images of half1.
There is no fine-tuning, so this cannot show whether survivors take over the work of the dead.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from compare_with_ranking import develop, load_signals, ranks, top  # noqa: E402
from src.common import ChannelMaskHookManager, load_group_map, prepare_model  # noqa: E402
from src.dynamics import TrophicParams, trophic_support  # noqa: E402


def unexplained(alive, importance, correlation):
    """Share of the layer's importance lost in dead channels that the survivors cannot rebuild linearly."""
    c = np.nan_to_num(correlation.astype(np.float64))
    np.fill_diagonal(c, 1.0)
    a, d = np.flatnonzero(alive), np.flatnonzero(~alive)
    solved = np.linalg.solve(c[np.ix_(a, a)] + 1e-3 * np.eye(len(a)), c[np.ix_(a, d)])
    r2 = np.clip((c[np.ix_(a, d)] * solved).sum(0), 0, 1)
    return float((importance[d] * (1 - r2)).sum() / importance.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--signals", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--num-images", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0, help="must match measure_signals.py")
    parser.add_argument("--lam", type=float, default=TrophicParams.lam)
    parser.add_argument("--p", type=float, default=TrophicParams.p)
    args = parser.parse_args()

    path = Path(args.signals)
    signals = load_signals(path)
    groups = load_group_map(path.with_name(f"{path.stem}_groups.json"))
    support = trophic_support(signals["half0", "importance"])
    params = TrophicParams(lam=args.lam, p=args.p)

    yolo = YOLO(args.weights)
    model = prepare_model(yolo.model).to(args.device).train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
    model.args = get_cfg(overrides={"imgsz": 640})
    data = {"names": yolo.names, "nc": len(yolo.names), "channels": 3}
    dataset = build_yolo_dataset(model.args, args.images, 8, data, mode="val")
    held_out = np.array_split(np.random.default_rng(args.seed).permutation(len(dataset)), 2)[1][: args.num_images]
    batches = []
    for start in range(0, len(held_out), 8):
        batch = dataset.collate_fn([dataset[int(i)] for i in held_out[start : start + 8]])
        batch = {k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        batch["img"] = batch["img"].float() / 255
        batches.append(batch)

    @torch.no_grad()
    def loss():
        return sum(model.loss(b)[0].sum().item() for b in batches) / len(held_out)

    dense = loss()
    print(f"dense loss {dense:.3f} on {len(held_out)} held-out images")
    rng = np.random.default_rng(args.seed)
    rows, quarter = [], []
    with ChannelMaskHookManager(model, groups) as masks:
        for g in groups:
            gid, n = g.group_id, g.num_channels
            importance, corr = signals["half0", "importance"][gid], signals["half0", "correlation"][gid]
            held = signals["half1", "importance"][gid], signals["half1", "correlation"][gid]

            def damage(alive):
                masks.update_mask(gid, alive)
                value = loss() - dense
                masks.update_mask(gid, np.ones(n, dtype=bool))
                return value

            quarter.append((support[gid], n, damage(top(importance, n - n // 4))))
            dyn = develop(importance, corr, params, support[gid])
            k = int(dyn.sum())
            if 0 < k < n:
                rank = top(importance, k)
                random = np.zeros(n, dtype=bool)
                random[rng.choice(n, k, replace=False)] = True
                rows.append([damage(m) for m in (dyn, rank, random)] + [unexplained(m, *held) for m in (dyn, rank, random)])

    r = np.array(rows)
    print(f"\n{len(r)} pruned layers, same number of channels for the three rules, lam={args.lam:g} p={args.p:g}")
    print(f"{'':34s}{'dynamics':>10s}{'ranking':>10s}{'random':>10s}")
    print(f"{'loss increase, median':34s}" + "".join(f"{v:10.3f}" for v in np.median(r[:, :3], axis=0)))
    print(f"{'loss increase, mean':34s}" + "".join(f"{v:10.3f}" for v in r[:, :3].mean(axis=0)))
    print(f"{'importance that cannot be rebuilt':34s}" + "".join(f"{v:10.3f}" for v in np.median(r[:, 3:], axis=0)))
    print(f"dynamics better than ranking: loss {(r[:, 0] < r[:, 1]).sum()}/{len(r)}, "
          f"rebuilding {(r[:, 3] < r[:, 4]).sum()}/{len(r)}")
    q = np.array(quarter)
    print("\nRemoving the 25% least useful channels of each layer: rank correlation of the loss increase with")
    print(f"  support s_L {np.corrcoef(ranks(q[:, 0]), ranks(q[:, 2]))[0, 1]:.2f}, "
          f"width {np.corrcoef(ranks(q[:, 1]), ranks(q[:, 2]))[0, 1]:.2f}")


if __name__ == "__main__":
    main()
