from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from .bars import BarSet
from .market import EPOCH, MULTIPLIERS, day_number, iso
from .models import (
    MIN_DAYS, MIN_OBS, Moments, PowerLaw, forecast_detail, interaction, slopes,
)
from .panel import Asset, Feed

log = logging.getLogger(__name__)
TARGETS = (5, 10, 20)
BASE = 10


@dataclass(frozen=True)
class Window:
    label: str
    train: list[int]
    test: list[int]

    def describe(self) -> dict:
        return {
            "scope": self.label,
            "train_start": iso(self.train[0]),
            "train_end": iso(self.train[-1]),
            "train_days": len(self.train),
            "test_start": iso(self.test[0]),
            "test_end": iso(self.test[-1]),
            "test_days": len(self.test),
        }

    @classmethod
    def split(cls, label: str, days: list[int]) -> Window:
        cut = len(days) * 3 // 5
        return cls(label, days[:cut], days[cut:])

    def sufficient(self) -> bool:
        return min(len(self.train), len(self.test)) >= MIN_DAYS


def quarter(day: int) -> str:
    d = EPOCH + timedelta(days=int(day))
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


class Analysis:
    def __init__(self, feed: Feed):
        self.feed = feed
        self.tables: dict[str, list[dict]] = defaultdict(list)
        self.notes: list[str] = []
        self.matched = 0

    @property
    def complete(self) -> bool:
        return self.matched == len(MULTIPLIERS)

    def run(self) -> None:
        assets = self.feed.assets
        active = [set(a.ranges) for a in assets.values()]
        common = sorted(set.intersection(*active))
        window = Window.split("matched", common)
        if not window.sufficient():
            self.notes.append(
                f"Only {len(common)} common active dates. "
                "Need at least 20 per split for a matched comparison."
            )
        for root, asset in assets.items():
            self.tables["coverage"].append(asset.coverage())
            dates = sorted(asset.ranges)
            log.info(f"{root}: {len(dates):,} dates retained")
            if window.sufficient():
                self.analyze(asset, window)
            native = Window.split("full_history", dates)
            if native.sufficient() and dates != common:
                self.analyze(asset, native)
            elif not native.sufficient():
                self.notes.append(f"{root} has too few active dates.")
            if root == "ETH":
                start = day_number("20240101")
                end = day_number("20260901")
                ref = Window("eth_2024", [d for d in dates if d < start],
                             [d for d in dates if start <= d < end])
                if ref.sufficient():
                    self.analyze(asset, ref)
        if not self.complete:
            self.notes.append("Four-asset comparison incomplete.")

    def analyze(self, asset: Asset, window: Window) -> None:
        info = {"asset": asset.root, **window.describe()}
        median = float(np.median([asset.daily[d] for d in window.train]))
        early = asset.minutes(window.train)
        later = asset.minutes(window.test)
        scale_range = TARGETS if window.label == "matched" else (BASE,)
        for target in scale_range:
            threshold = median / target
            before = BarSet.close(early, threshold)
            after = BarSet.close(later, threshold)
            fit, hold = before.sample, after.sample
            row = {
                **info, "grid": "minute", "target": target,
                "threshold_usd": threshold, "train_bars": before.total,
                "test_bars": after.total, "usd_retained": after.fraction,
                "test_days_with_pairs": len(np.unique(hold["day"])),
                **Moments.bars(hold).compare(Moments.bars(fit)),
            }
            if len(hold):
                row["median_minutes"] = float(np.median(hold["minutes"]))
                row["single_bucket"] = float(np.mean(hold["buckets"] == 1))
            self.tables["scales"].append(row)
            if target != BASE:
                continue
            if min(len(fit), len(hold)) < MIN_OBS:
                self.notes.append(f"{asset.root} {window.label} has "
                                  "fewer than 30 pairs in a split.")
                continue
            scale = float(fit["flow"].std(ddof=1))
            base = slopes(hold, scale)
            if not scale or not base or not np.isfinite(row["next_bar_r2"]):
                self.notes.append(
                    f"{asset.root} {window.label} has a singular fit."
                )
                continue
            row = {
                **row, "flow_train_sd": scale, **base,
                **forecast_detail(fit, hold),
                **PowerLaw.estimate(hold), **interaction(hold, fit, scale),
            }
            self.tables["summary"].append(row)
            self.subgroups(info, fit, hold, scale)
            if window.label == "matched":
                self.matched += 1
                log.info(
                    f"  {len(hold):,} test pairs   "
                    f"same-bar R2 {row['same_bar_r2']:.4f}   "
                    f"forecast R2 {row['next_bar_r2']:.6f}"
                )
        if window.label == "matched":
            past = Moments.seconds(asset, window.train)
            future = Moments.seconds(asset, window.test)
            self.tables["scales"].append(
                {**info, "grid": "strict_10s", **future.compare(past)}
            )

    def subgroups(self, info: dict, fit: np.ndarray,
                  hold: np.ndarray, scale: float) -> None:
        meta = {k: info[k] for k in ("asset", "scope")}
        cut = np.quantile(fit["prev_spread"], [1 / 3, 2 / 3])
        group = np.searchsorted(cut, hold["prev_spread"])
        for i, name in enumerate(("narrow", "middle", "wide")):
            rows = hold[group == i]
            spread = np.median(rows["prev_spread"]) if len(rows) else None
            self.tables["spreads"].append({
                **meta, "group": name, "n": len(rows),
                "cut1_bp": cut[0], "cut2_bp": cut[1],
                "median_bp": spread, **slopes(rows, scale)
            })
        calibration = Moments.bars(fit)
        keys = np.array([quarter(d) for d in hold["day"]])
        for key in np.unique(keys):
            rows = hold[keys == key]
            self.tables["quarters"].append({
                **meta, "quarter": str(key),
                **Moments.bars(rows).compare(calibration),
                **slopes(rows, scale),
            })
