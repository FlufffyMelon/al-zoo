"""Check that dft_lbfgs_optimize.LBFGS reproduces GOLF.optim.LBFGS as the NNP eval uses it.

The NNP eval drives the torch optimizer with ``step(closure)`` and max_iter=5 per
env step (configs/policy/lbfgs_evaluate.yaml). Here both optimizers relax the same
Morse cluster (float64) and the sequences of geometries at which they request a
gradient are compared. Near convergence torch ends a step early (|dE| < 1e-9) and
re-evaluates the same geometry at the start of the next one; those repeats are
dropped, they do not change the iterates.

  uv run --with torch --with numpy --with redis --with lmdb --with orjson \
      python scripts/dft_lbfgs/test_lbfgs_equivalence.py
"""

import asyncio
import importlib.util
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TorchLBFGS = _load("lbfgs_pytorch", os.path.join(REPO_ROOT, "GOLF", "optim", "lbfgs_pytorch.py")).LBFGS
NumpyLBFGS = _load("dft_lbfgs_optimize", os.path.join(HERE, "dft_lbfgs_optimize.py")).LBFGS


BONDS = None  # (i, j, r0) of the toy "molecule", set per trial


def morse_energy(pos: torch.Tensor) -> torch.Tensor:
    i, j, r0 = BONDS
    r = (pos[i] - pos[j]).pow(2).sum(-1).sqrt()
    return (0.1 * (1 - torch.exp(-1.2 * (r - r0))) ** 2).sum()


def energy_and_grad(x: np.ndarray):
    with torch.enable_grad():  # torch LBFGS.step disables grad around the closure
        pos = torch.tensor(x.reshape(-1, 3), dtype=torch.float64, requires_grad=True)
        e = morse_energy(pos)
        (g,) = torch.autograd.grad(e, pos)
    return e.item(), g.numpy().ravel()


def run_torch(x0: np.ndarray, n_env_steps: int, max_iter: int = 5):
    pos = torch.tensor(x0.reshape(-1, 3), dtype=torch.float64, requires_grad=True)
    opt = TorchLBFGS([pos], lr=1, max_iter=max_iter)
    visited = []

    async def closure():
        opt.zero_grad()
        visited.append(pos.detach().numpy().ravel().copy())
        e, g = energy_and_grad(visited[-1])
        pos.grad = torch.tensor(g.reshape(-1, 3))
        return torch.tensor(e)

    async def main():
        for _ in range(n_env_steps):
            await opt.step(closure)

    asyncio.run(main())
    return visited


def run_numpy(x0: np.ndarray, n_evals: int):
    opt = NumpyLBFGS()
    x = x0.copy()
    visited = []
    for _ in range(n_evals):
        visited.append(x.copy())
        e, g = energy_and_grad(x)
        x, reason = opt.step(x, e, g)
        if reason is not None:
            break
    return visited


def drop_repeats(visited):
    return [x for i, x in enumerate(visited) if i == 0 or not np.array_equal(x, visited[i - 1])]


def main():
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(5):
        n_atoms = int(rng.integers(8, 30))
        grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n_atoms]
        ideal = grid * 1.5
        # Bond every pair up to second neighbours, at its ideal-grid distance.
        dist = np.linalg.norm(ideal[:, None] - ideal[None], axis=-1)
        i, j = np.where(np.triu(dist < 2.2, 1))
        global BONDS
        BONDS = (torch.tensor(i), torch.tensor(j), torch.tensor(dist[i, j]))
        x0 = (ideal + rng.normal(scale=0.2, size=grid.shape)).ravel()
        t = drop_repeats(run_torch(x0, n_env_steps=40))
        n = run_numpy(x0, n_evals=len(t))
        assert len(n) == len(t), (len(n), len(t))
        diff = max(np.abs(a - b).max() for a, b in zip(t, n))
        e_first, e_last = energy_and_grad(t[0])[0], energy_and_grad(t[-1])[0]
        print(f"trial {trial}: {n_atoms} atoms, {len(t)} gradient evals, E {e_first:.4f} -> {e_last:.4f}, "
              f"max |x_torch - x_numpy| = {diff:.2e}")
        worst = max(worst, diff)
    assert worst < 1e-6, worst  # float64 round-off, amplified over ~100 iterations
    print("OK: same iterates (40 env steps x max_iter=5 == one uninterrupted run)")


if __name__ == "__main__":
    sys.exit(main())
