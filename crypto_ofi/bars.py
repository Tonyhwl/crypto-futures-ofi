from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import DAY

SAMPLE = np.dtype([
    ("day", "<i8"), ("flow", "<f8"), ("lag", "<f8"), ("dp", "<f8"),
    ("bp", "<f8"), ("prev_spread", "<f8"), ("minutes", "<f8"),
    ("buckets", "<i8"), ("block", "<i8"),
])


@dataclass
class BarSet:
    sample: np.ndarray
    total: int
    fraction: float

    @classmethod
    def close(cls, minutes: np.ndarray, threshold: float) -> BarSet:
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Expected a positive dollar threshold")
        first, last = [], []
        start = 0
        running = 0.0
        resets = minutes["reset"].tolist()
        for i, amount in enumerate(minutes["usd"].tolist()):
            if resets[i]:
                start, running = i, 0.0
            running += amount
            if running >= threshold:
                first.append(start)
                last.append(i)
                start, running = i + 1, 0.0

        begin = np.asarray(first, dtype=int)
        end = np.asarray(last, dtype=int)
        empty = np.empty(0, SAMPLE)
        if len(end) == 0:
            return cls(empty, 0, 0.0)
        boundaries = np.column_stack([begin, end + 1]).ravel()
        complete = np.add.reduceat(
            np.append(minutes["flow"], 0), boundaries
        )[::2]
        volume = np.add.reduceat(
            np.append(minutes["usd"], 0), boundaries
        )[::2]
        kept = float(volume.sum() / minutes["usd"].sum())
        adjacent = (begin[1:] == end[:-1] + 1)
        valid = adjacent & ~minutes["reset"][begin[1:]]
        cur = np.flatnonzero(valid) + 1
        px = minutes["mid"][end]
        ts = minutes["ts"][end]
        data = np.empty(len(cur), SAMPLE)
        data["day"] = ts[cur] // DAY
        data["flow"] = complete[cur]
        data["lag"] = complete[cur - 1]
        data["dp"] = px[cur] - px[cur - 1]
        data["bp"] = 1e4 * data["dp"] / px[cur - 1]
        data["prev_spread"] = minutes["spread"][end[cur - 1]]
        data["minutes"] = (ts[cur] - ts[cur - 1]) / 60
        data["buckets"] = end[cur] - begin[cur] + 1
        data["block"] = np.cumsum(minutes["reset"])[end[cur]]
        return cls(data, len(end), kept)
