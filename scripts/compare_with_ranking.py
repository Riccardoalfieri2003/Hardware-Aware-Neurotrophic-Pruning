"""Compare the trophic dynamics with a plain utility ranking on measured signals.

Usage: python scripts/compare_with_ranking.py runs/signals/yolov8n.npz
Preliminary to Test D0: it says which channels differ, not whether the choice is better.
Channels chosen on one half of the images are also compared with those chosen on the other
half: the dynamics is a rule of its own only if it agrees more with itself than with the ranking.
"""

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_group_map  # noqa: E402
from src.common.lut import MockStepLatencyLUT  # noqa: E402
from src.dynamics import TrophicLayer, TrophicParams, trophic_support  # noqa: E402

LUT = MockStepLatencyLUT()


def load_signals(path):
    signals = defaultdict(dict)
    for key, value in np.load(path).items():
        part, kind, gid = key.split("/")
        signals[part, kind][gid] = value
    return signals


def develop(importance, correlation, params, support=1.0, updates=60):
    layer = TrophicLayer("layer", len(importance), params, LUT, support)
    for _ in range(updates):
        layer.step(importance, correlation)
    return layer.alive


def top(importance, n):
    keep = np.zeros(len(importance), dtype=bool)
    keep[np.argsort(-importance, kind="stable")[:n]] = True
    return keep


def jaccard(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def ranks(v):
    return np.argsort(np.argsort(v))


def describe(groups, signals):
    imp, corr = signals["all", "importance"], signals["all", "correlation"]
    support = trophic_support(imp)
    halves = [trophic_support(signals[h, "importance"]) for h in ("half0", "half1")]
    rows = []
    for g in groups:
        c = np.abs(np.nan_to_num(corr[g.group_id]))
        off = c[~np.eye(len(c), dtype=bool)]
        nearest = np.max(c - np.eye(len(c)), axis=1)
        u = [signals[h, "importance"][g.group_id] for h in ("half0", "half1")]
        rows.append((g.partition, off.mean(), np.median(nearest), (nearest > 0.8).mean(), support[g.group_id],
                     np.corrcoef(ranks(u[0]), ranks(u[1]))[0, 1],
                     halves[0][g.group_id] / halves[1][g.group_id]))
    print("Layer signals, median over layers [min-max]")
    print(f"{'partition':10s} {'layers':>6s}  {'mean |rho|':>18s}  {'nearest |rho|':>18s}  {'share with a >0.8':>18s}"
          f"  {'support s_L':>20s}  {'rank corr halves':>18s}")
    for part in ("backbone", "neck", "head", "all"):
        r = np.array([x[1:] for x in rows if part in (x[0], "all")])
        cells = [f"{np.median(r[:, i]):.2f} [{r[:, i].min():.2f}-{r[:, i].max():.2f}]" for i in range(5)]
        print(f"{part:10s} {len(r):6d}  {cells[0]:>18s}  {cells[1]:>18s}  {cells[2]:>18s}  {cells[3]:>20s}  {cells[4]:>18s}")
    ratio = np.array([x[6] for x in rows])
    log_width = np.log([g.num_channels for g in groups])
    print(f"Correlation of log s_L with log width: {np.corrcoef(np.log([x[4] for x in rows]), log_width)[0, 1]:.2f}")
    print(f"s_L from one half over the other: {ratio.min():.2f}-{ratio.max():.2f}\n")
    ordered = sorted(((x[4], g.group_id, g.num_channels) for x, g in zip(rows, groups)))
    print("Lowest support: ", ", ".join(f"{n} ({w} ch) {s:.2f}" for s, n, w in ordered[:4]))
    print("Highest support:", ", ".join(f"{n} ({w} ch) {s:.2f}" for s, n, w in ordered[-4:]), "\n")


SETTINGS = (dict(lam=0), dict(lam=1), dict(lam=2), dict(lam=1, p=1), dict(lam=1, p=4),
            dict(lam=1, kappa=0), dict(lam=1, gamma=0), dict(lam=1, gamma=1))


def compare_setting(path, genes):
    """One line of the table: the same genes on every layer."""
    signals = load_signals(path)
    support = trophic_support(signals["all", "importance"])
    params = TrophicParams(**genes)
    kept, total, empty, full, js = 0, 0, 0, 0, []
    for gid, importance in signals["all", "importance"].items():
        dyn = {part: develop(signals[part, "importance"][gid], signals[part, "correlation"][gid], params, support[gid])
               for part in ("all", "half0", "half1")}
        n = int(dyn["all"].sum())
        kept, total = kept + n, total + len(importance)
        empty, full = empty + (n == 0), full + (n == len(importance))
        if 0 < n < len(importance):
            rank = {h: top(signals[h, "importance"][gid], int(dyn[h].sum())) for h in ("half0", "half1")}
            js.append((jaccard(dyn["all"], top(importance, n)),
                       jaccard(dyn["half0"], dyn["half1"]),
                       (jaccard(dyn["half0"], rank["half1"]) + jaccard(dyn["half1"], rank["half0"])) / 2))
    js = np.array(js).reshape(-1, 3)
    med = np.median(js, axis=0) if len(js) else [np.nan] * 3
    label = f"lam={params.lam:g} p={params.p:g} kappa={params.kappa:g} gamma={params.gamma:g}"
    return (f"{label:38s} {kept / total:5.0%} {empty:5d} {full:9d} | {med[0]:11.2f} {med[1]:13.2f} {med[2]:13.2f}"
            f"   {(js[:, 1] > js[:, 2]).sum()}/{len(js)}")


def compare(path):
    print(f"{'setting':38s} {'kept':>5s} {'empty':>5s} {'untouched':>9s} | Jaccard, median over pruned layers")
    print(f"{'':60s} | {'same images':>11s} {'other half:':>13s} {'other half:':>13s}   layers where the")
    print(f"{'':60s} | {'dyn vs rank':>11s} {'dyn vs dyn':>13s} {'dyn vs rank':>13s}   dynamics agrees more with itself")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for line in pool.map(compare_setting, [path] * len(SETTINGS), SETTINGS):
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("signals")
    path = Path(parser.parse_args().signals)
    groups = list(load_group_map(path.with_name(f"{path.stem}_groups.json")))
    signals = load_signals(path)
    describe(groups, signals)
    compare(path)


if __name__ == "__main__":
    main()
