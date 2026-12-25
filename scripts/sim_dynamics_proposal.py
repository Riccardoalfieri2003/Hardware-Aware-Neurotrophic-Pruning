"""Synthetic check of the dynamics proposed in PROPOSAL_dynamics.md (no YOLO, no GPU).

Correlated random activations, log-normal utilities and the mock 16-channel LUT:
the numbers show how the equations behave, not how a real network will be pruned.

Usage: python scripts/sim_dynamics_proposal.py {kappa,update,support}
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.lut import MockStepLatencyLUT, compute_tile_costs  # noqa: E402

LUT = MockStepLatencyLUT()
SEEDS = range(20)


def make_layer(n, seed, n_dups=0):
    """Return (correlation matrix, utilities). In each duplicate pair (2j, 2j+1) the second is 30% less useful."""
    g = np.random.default_rng(seed)
    f = 20
    x = g.normal(size=(2000, f)) @ g.normal(size=(f, n)) + np.sqrt(f) * g.normal(size=(2000, n))
    u = g.lognormal(0, 0.6, n)
    for j in range(n_dups):
        x[:, 2 * j + 1] = x[:, 2 * j] + 0.1 * x[:, 2 * j].std() * g.normal(size=2000)
        u[2 * j], u[2 * j + 1] = 2.0, 1.4
    return np.corrcoef(x.T), u


def develop(corr, u, kappa, lam=1.0, p=2, gamma=0.0, support=1.0, update="exp", rescale_cost=True,
            beta=0.9, bias_corr=True, steps=60, eta0=0.3, d=0.97, theta=0.1, k=5):
    """Run the dynamics on one layer. Return (alive mask, largest fraction of the layer killed in one update)."""
    n = len(u)
    abundance, alive, below, burst = np.ones(n), np.ones(n, bool), np.zeros(n), 0
    for t in range(steps):
        warmup = 1 if bias_corr else 1 - beta ** (t + 1)
        alpha = lam * np.abs(warmup * corr) ** p
        np.fill_diagonal(alpha, 1)
        cost = compute_tile_costs(LUT, "layer", abundance, alive) * (alive.sum() if rescale_cost else 1)
        growth = support**gamma * u / u[alive].mean() - kappa * cost
        delta = eta0 * d**t * (growth - alpha @ abundance)
        factor = np.exp(delta) if update == "exp" else 1 + delta
        abundance = np.where(alive, np.maximum(abundance * factor, 1e-6), 0)
        below = np.where(abundance < theta, below + 1, 0)
        dead = alive & (below >= k)
        burst = max(burst, dead.sum())
        alive &= ~dead
        abundance = abundance * alive
        if not alive.any():
            break
    return alive, burst / n


def survivors(n, **kw):
    return [int(develop(*make_layer(n, s), **kw)[0].sum()) for s in SEEDS]


def show(v):
    return f"{np.median(v):.0f} [{min(v)}-{max(v)}]"


def exp_kappa():
    print("Survivors, median [min-max] over 20 seeds; aligned = pruned widths that are multiples of 16")
    for n in (64, 128, 256):
        for rescale in (False, True):
            for kappa in (0, 0.1, 0.25, 0.5, 1):
                v = survivors(n, kappa=kappa, rescale_cost=rescale)
                pruned = [w for w in v if w < n]
                aligned = sum(w % 16 == 0 for w in pruned)
                print(f"n={n} cost={'new' if rescale else 'old'} kappa={kappa}: {show(v)} aligned={aligned}/{len(pruned)}")


def exp_update():
    print("256 channels, kappa=0.25: largest fraction of the layer dying in one update")
    for p in (1, 2):
        for update in ("euler", "exp"):
            for eta0 in (0.1, 0.3):
                runs = [develop(*make_layer(256, s), 0.25, p=p, update=update, eta0=eta0) for s in SEEDS]
                print(f"p={p} {update} eta0={eta0}: burst={np.median([b for _, b in runs]):.2f} "
                      f"survivors={show([int(a.sum()) for a, _ in runs])} emptied={sum(not a.any() for a, _ in runs)}/20")
    print("256 channels, kappa=0, 30 updates: survivors without / with bias correction")
    for beta in (0.8, 0.99):
        v = [survivors(256, kappa=0, beta=beta, bias_corr=b, steps=30) for b in (False, True)]
        print(f"beta={beta}: {show(v[0])} / {show(v[1])}")


def exp_support():
    print("128 channels, 10 duplicate pairs, kappa=0.25: survivors | pairs with one / both / none alive (of 200)")
    for gamma in (0, 0.5, 1):
        for support in (0.25, 0.5, 1, 2, 4) if gamma else (1,):
            runs = [develop(*make_layer(128, s, 10), 0.25, gamma=gamma, support=support)[0] for s in SEEDS]
            c = [0, 0, 0]
            for a in runs:
                for j in range(10):
                    c[int(a[2 * j]) + int(a[2 * j + 1])] += 1
            print(f"gamma={gamma} support={support}: {show([int(a.sum()) for a in runs])} | {c[1]} / {c[2]} / {c[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=("kappa", "update", "support"))
    {"kappa": exp_kappa, "update": exp_update, "support": exp_support}[parser.parse_args().experiment]()
