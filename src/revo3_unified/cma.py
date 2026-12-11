"""Pure-NumPy Hansen CMA-ES optimizer on normalized [0, 1]^D hypercube."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


class PureCMAES:
    """Clean NumPy implementation of Hansen's CMA-ES with smooth reflection on [0, 1]^D."""

    def __init__(
        self,
        x0_unit: np.ndarray,
        sigma0: float = 0.20,
        popsize: int | None = None,
        seed: int = 42,
    ):
        self.dim = int(len(x0_unit))
        self.rng = np.random.default_rng(seed)
        self.lam = int(popsize) if popsize is not None else (4 + int(3 * math.log(max(2, self.dim))))
        self.mu = max(1, self.lam // 2)
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = weights / np.sum(weights)
        self.mueff = float(1.0 / np.sum(self.weights**2))

        self.cc = (4.0 + self.mueff / self.dim) / (self.dim + 4.0 + 2.0 * self.mueff / self.dim)
        self.cs = (self.mueff + 2.0) / (self.dim + self.mueff + 5.0)
        self.c1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((self.dim + 2.0) ** 2 + self.mueff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (self.dim + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim**2))

        self.mean = np.clip(np.asarray(x0_unit, dtype=np.float64), 0.0, 1.0)
        self.sigma = float(sigma0)
        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.gen = 0
        self.best_x = self.mean.copy()
        self.best_f = float("inf")
        self.archive: list[tuple[float, np.ndarray]] = []

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.lam, self.dim))
        y = (z * self.D[None, :]) @ self.B.T
        x_raw = self.mean[None, :] + self.sigma * y
        x_ref = np.where(x_raw < 0.0, -x_raw, x_raw)
        x_ref = np.where(x_ref > 1.0, 2.0 - x_ref, x_ref)
        x_unit = np.clip(x_ref, 0.0, 1.0)
        if self.gen == 0:
            x_unit[0] = self.mean.copy()
        return x_unit

    def tell(self, xs: np.ndarray, fs: np.ndarray) -> None:
        order = np.argsort(fs)
        xs_ord = xs[order]
        fs_ord = fs[order]
        if float(fs_ord[0]) < self.best_f:
            self.best_f = float(fs_ord[0])
            self.best_x = xs_ord[0].copy()
        for k in range(min(4, len(fs_ord))):
            self.archive.append((float(fs_ord[k]), xs_ord[k].copy()))

        old_mean = self.mean.copy()
        self.mean = np.clip(np.sum(self.weights[:, None] * xs_ord[: self.mu], axis=0), 0.0, 1.0)
        step = (self.mean - old_mean) / max(self.sigma, 1e-8)

        inv_sqrt_C = (self.B * (1.0 / np.maximum(self.D, 1e-6))[None, :]) @ self.B.T
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (inv_sqrt_C @ step)
        norm_ps = float(np.linalg.norm(self.ps))
        hsig = 1.0 if norm_ps / math.sqrt(max(1e-12, 1.0 - (1.0 - self.cs) ** (2 * (self.gen + 1)))) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chiN else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * step

        artmp = (xs_ord[: self.mu] - old_mean[None, :]) / max(self.sigma, 1e-8)
        c_mu_mat = (artmp.T * self.weights[None, :]) @ artmp
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * c_mu_mat
        )
        self.C = 0.5 * (self.C + self.C.T) + 1e-7 * np.eye(self.dim)
        self.sigma *= math.exp((self.cs / self.damps) * (norm_ps / self.chiN - 1.0))
        self.sigma = float(np.clip(self.sigma, 1e-4, 0.45))

        eigvals, eigvecs = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(eigvals, 1e-10))
        self.B = eigvecs
        self.gen += 1


def run_cmaes(
    loss_fn: Callable[[np.ndarray], float],
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    generations: int = 16,
    popsize: int = 12,
    sigma0: float = 0.20,
    seed: int = 42,
    batch_loss_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, float, list[tuple[float, np.ndarray]]]:
    """Minimize `loss_fn(x)` (or batched `batch_loss_fn(xs)`) inside `[lo, hi]` using normalized `PureCMAES`."""
    span = np.maximum(hi - lo, 1e-9)
    x0_u = np.clip((x0 - lo) / span, 0.0, 1.0)
    cma = PureCMAES(x0_u, sigma0=sigma0, popsize=popsize, seed=seed)
    for _ in range(generations):
        xs_u = cma.ask()
        xs_phys = lo[None, :] + xs_u * span[None, :]
        if batch_loss_fn is not None:
            fs = np.asarray(batch_loss_fn(xs_phys), dtype=np.float64)
        else:
            fs = np.array([float(loss_fn(x)) for x in xs_phys], dtype=np.float64)
        cma.tell(xs_u, fs)
    elites = sorted(((f, lo + xu * span) for f, xu in cma.archive), key=lambda t: t[0])
    return lo + cma.best_x * span, float(cma.best_f), elites
