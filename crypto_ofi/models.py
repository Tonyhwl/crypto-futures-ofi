from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .panel import LEVEL, Asset

MIN_OBS = 30
MIN_DAYS = 20
INTERCEPT, FLOW, LAG, PRICE, BP = range(5)
CURRENT = (INTERCEPT, FLOW, LAG)
LAGGED = (INTERCEPT, LAG)


@dataclass
class Fit:
    coef: np.ndarray
    t: np.ndarray
    r2: float

    @classmethod
    def estimate(cls, y: np.ndarray, xs: tuple,
                 block: np.ndarray) -> Fit | None:
        if len(y) < MIN_OBS or not np.ptp(y):
            return None
        design = np.column_stack((np.ones(len(y)), *xs))
        beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < len(beta):
            return None
        errors = y - design @ beta
        centered = y - y.mean()
        r2 = 1.0 - (errors @ errors) / (centered @ centered)
        moment = design * errors[:, None]
        meat = moment.T @ moment
        for k in range(1, 6):
            keep = block[k:] == block[:-k]
            lag = moment[k:][keep].T @ moment[:-k][keep]
            meat += (1 - k / 6) * (lag + lag.T)
        bread = np.linalg.pinv(design.T @ design, hermitian=True)
        se = np.sqrt(np.maximum(0, np.diag(bread @ meat @ bread)))
        t = np.full(len(beta), np.nan)
        np.divide(beta, se, out=t, where=se > 1e-14)
        return cls(beta, t, float(r2))


@dataclass
class Moments:
    gram: np.ndarray = field(default_factory=lambda: np.zeros((5, 5)))

    def update(self, flow: np.ndarray, lag: np.ndarray, dp: np.ndarray,
               bp: np.ndarray) -> None:
        x = np.column_stack((np.ones(len(dp)), flow, lag, dp, bp))
        self.gram += x.T @ x

    @classmethod
    def bars(cls, rows: np.ndarray) -> Moments:
        total = cls()
        total.update(rows["flow"], rows["lag"], rows["dp"], rows["bp"])
        return total

    @classmethod
    def seconds(cls, asset: Asset, days: list[int]) -> Moments:
        total = cls()
        tail = np.empty(0, LEVEL)
        for rows in asset.chunks(days):
            data = np.concatenate([tail, rows])
            tail = data[-2:].copy()
            pair = (np.diff(data["ts"]) == 10) & ~data["reset"][1:]
            i = np.flatnonzero(pair[:-1] & pair[1:]) + 2
            prev = data["mid"][i - 1]
            dp = data["mid"][i] - prev
            total.update(data["flow"][i], data["flow"][i - 1],
                         dp, dp / prev * 1e4)
        return total

    @property
    def n(self) -> int:
        return int(self.gram[0, 0])

    def model(self, features: tuple, y: int) -> np.ndarray | None:
        if self.n < MIN_OBS:
            return None
        g = self.gram
        a = g[np.ix_(features, features)]
        if np.linalg.matrix_rank(a) < len(features):
            return None
        beta = np.zeros(5)
        beta[list(features)] = np.linalg.solve(a, g[list(features), y])
        return beta

    def skill(self, train: Moments, features: tuple, y: int) -> float:
        beta = train.model(features, y)
        if beta is None or self.n < MIN_OBS:
            return math.nan
        residual = -beta
        residual[y] = 1
        naive = np.zeros(5)
        naive[0], naive[y] = -train.gram[0, y] / train.n, 1
        sse = residual @ self.gram @ residual
        ref = naive @ self.gram @ naive
        return float(1 - max(sse, 0) / ref) if ref > 0 else math.nan

    def compare(self, train: Moments) -> dict:
        return {
            "train_n": train.n, "test_n": self.n,
            "same_bar_r2": self.skill(self, CURRENT, PRICE),
            "same_bar_bp_r2": self.skill(self, CURRENT, BP),
            "lag_only_refit_r2": self.skill(self, LAGGED, PRICE),
            "next_bar_r2": self.skill(train, LAGGED, BP),
            "next_bar_price_r2": self.skill(train, LAGGED, PRICE),
            "same_bar_fixed_r2": self.skill(train, CURRENT, PRICE)
        }


def forecast_detail(train: np.ndarray, test: np.ndarray) -> dict:
    model = Moments.bars(train).model(LAGGED, BP)
    if model is None:
        return {}
    forecast = model[INTERCEPT] + model[LAG] * test["lag"]
    benchmark = train["bp"].mean()
    error = (test["bp"] - forecast)**2
    base = (test["bp"] - benchmark)**2
    detail = {
        "forecast_intercept_bp": model[INTERCEPT],
        "forecast_bp_per_contract": model[LAG],
        "benchmark_mean_bp": benchmark,
        "forecast_rmse_bp": np.sqrt(error.mean()),
        "benchmark_rmse_bp": np.sqrt(base.mean()),
    }
    days, codes = np.unique(test["day"], return_inverse=True)
    if len(days) < MIN_DAYS:
        return detail
    losses = np.column_stack([
        np.bincount(codes, weights=x) for x in (error, base)
    ])
    rng = np.random.default_rng(42)
    prob = np.full(len(days), 1 / len(days))
    weights = rng.multinomial(len(days), prob, size=500)
    sse, ref = (weights @ losses).T
    keep = ref > 0
    if keep.sum() >= 450:
        r2 = 1 - sse[keep] / ref[keep]
        lo, hi = np.quantile(r2, [0.025, 0.975])
        detail.update(next_bar_r2_low=lo, next_bar_r2_high=hi)
    return detail


class PowerLaw:
    grid = np.arange(30, 131, 2) / 100
    reps = 500

    @classmethod
    def estimate(cls, rows: np.ndarray) -> dict:
        days, codes = np.unique(rows["day"], return_inverse=True)
        if len(days) < 10 or len(rows) < MIN_OBS:
            return {}
        x, y = rows["flow"], rows["dp"]
        if not np.ptp(y) or len(np.unique(abs(x[x != 0]))) < 3:
            return {}

        def grouped(array: np.ndarray) -> np.ndarray:
            return np.bincount(codes, weights=array)

        cols = [np.bincount(codes), grouped(y), grouped(y * y)]
        for g in cls.grid:
            f = np.sign(x) * abs(x)**g
            cols.extend([grouped(f), grouped(f * f), grouped(f * y)])
        rng = np.random.default_rng(42)
        prob = np.full(len(days), 1 / len(days))
        boot = rng.multinomial(len(days), prob, size=cls.reps)
        weights = np.vstack((np.ones(len(days)), boot))
        totals = weights @ np.column_stack(cols)
        n, sy, sy2 = totals[:, :3].T[:, :, None]
        sx, sx2, sxy = (totals[:, i::3] for i in range(3, 6))
        with np.errstate(divide="ignore", invalid="ignore"):
            sxx = sx2 - sx**2 / n
            syy = sy2 - sy**2 / n
            fits = (sxy - sx * sy / n)**2 / (sxx * syy)
        good = np.all(np.isfinite(fits), axis=1)
        if not good[0] or good.sum() < cls.reps * 0.9:
            return {}
        gammas = cls.grid[fits[good].argmax(axis=1)]
        lo, hi = np.quantile(gammas[1:], [0.025, 0.975])
        return {
            "power": gammas[0], "power_low": lo, "power_high": hi,
            "power_r2": fits[0].max(), "power_boots": len(gammas) - 1,
            "grid_edge": gammas[0] in (cls.grid[0], cls.grid[-1]),
        }


def slopes(rows: np.ndarray, scale: float) -> dict:
    x, lag = rows["flow"], rows["lag"]
    fit = Fit.estimate(rows["dp"], (x, lag), rows["block"])
    bp = Fit.estimate(rows["bp"], (x, lag), rows["block"])
    if fit is None or bp is None:
        return {}
    return {
        "price_per_contract": fit.coef[1], "t_flow": fit.t[1],
        "price_lag_coef": fit.coef[2], "t_lag": fit.t[2],
        "bp_per_contract": bp.coef[1], "bp_per_train_sd": bp.coef[1] * scale,
        "same_bar_r2": fit.r2, "same_bar_bp_r2": bp.r2,
    }


def interaction(sample: np.ndarray, train: np.ndarray, scale: float) -> dict:
    s = sample["prev_spread"] - np.median(train["prev_spread"])
    x, lag = sample["flow"] / scale, sample["lag"] / scale
    f = Fit.estimate(sample["bp"], (x, lag, s, x * s), sample["block"])
    if f is None:
        return {}
    return {"spread_coef": f.coef[4], "spread_t": f.t[4]}
